use std::fmt::Display;
use std::io;
use std::net::{TcpListener, TcpStream};
#[cfg(all(target_os = "linux", feature = "io-uring"))]
use std::sync::atomic::AtomicBool;
use std::sync::atomic::{AtomicU8, Ordering};
#[cfg(all(target_os = "linux", feature = "io-uring"))]
use std::sync::{Mutex, OnceLock};

const BACKEND_IO_URING: u8 = 1;
static ACTIVE_BACKEND: AtomicU8 = AtomicU8::new(0);

#[cfg(all(target_os = "linux", feature = "io-uring"))]
const SEND_ZC_MIN_BYTES: usize = 1024 * 1024;

#[cfg(all(target_os = "linux", feature = "io-uring"))]
#[inline]
pub(super) fn should_try_send_zc(len: usize) -> bool {
    send_zc_eligible(len) && !SEND_ZC_UNSUPPORTED.load(Ordering::Relaxed)
}

#[cfg(all(target_os = "linux", feature = "io-uring"))]
fn send_zc_eligible(len: usize) -> bool {
    len >= SEND_ZC_MIN_BYTES
}

#[cfg(all(target_os = "linux", feature = "io-uring"))]
fn send_result_needs_notification(_result: i32, flags: u32) -> bool {
    io_uring::cqueue::more(flags)
}

#[cfg(all(target_os = "linux", feature = "io-uring"))]
fn send_result_allows_copy_fallback(result: i32, bytes_sent: usize) -> bool {
    result == -95 && bytes_sent == 0 // Linux EOPNOTSUPP
}

#[cfg(all(target_os = "linux", feature = "io-uring"))]
static SEND_RING: OnceLock<Option<Mutex<io_uring::IoUring>>> = OnceLock::new();
#[cfg(all(target_os = "linux", feature = "io-uring"))]
static SEND_USER_DATA: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
#[cfg(all(target_os = "linux", feature = "io-uring"))]
static SEND_ZC_UNSUPPORTED: AtomicBool = AtomicBool::new(false);

/// Writes an HTTP response through SEND_ZC when the optional Linux feature and kernel support it.
/// `None` means no bytes were submitted, so the caller can safely use `write_all`.
#[cfg(all(target_os = "linux", feature = "io-uring"))]
pub(super) fn send_response_zc(stream: &TcpStream, bytes: &[u8]) -> Option<io::Result<()>> {
    use io_uring::{opcode, types, IoUring, Probe};
    use std::os::fd::AsRawFd;

    if !should_try_send_zc(bytes.len()) || bytes.len() > u32::MAX as usize {
        return None;
    }

    let ring = SEND_RING.get_or_init(|| {
        let ring = IoUring::new(8).ok()?;
        let mut probe = Probe::new();
        ring.submitter().register_probe(&mut probe).ok()?;
        probe
            .is_supported(opcode::SendZc::CODE)
            .then(|| Mutex::new(ring))
    });
    let ring = ring.as_ref()?;
    let mut ring = match ring.lock() {
        Ok(ring) => ring,
        Err(_) => return Some(Err(io::Error::other("SEND_ZC ring lock poisoned"))),
    };

    let mut offset = 0usize;
    while offset < bytes.len() {
        let user_data = SEND_USER_DATA.fetch_add(1, Ordering::Relaxed);
        let len = bytes.len() - offset;
        let entry = opcode::SendZc::new(
            types::Fd(stream.as_raw_fd()),
            bytes[offset..].as_ptr(),
            len as u32,
        )
        .build()
        .user_data(user_data);
        {
            let mut submission = ring.submission();
            // SAFETY: `bytes` remains borrowed and unchanged until this operation's notification
            // CQE has been consumed. The TcpStream remains borrowed for the complete send loop.
            if unsafe { submission.push(&entry) }.is_err() {
                return Some(Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "SEND_ZC submission queue full",
                )));
            }
        }
        if let Err(error) = ring.submit_and_wait(1) {
            return Some(Err(error));
        }

        let (result, flags) = match ring.completion().next() {
            Some(cqe) if cqe.user_data() == user_data => (cqe.result(), cqe.flags()),
            Some(_) => return Some(Err(io::Error::other("unexpected SEND_ZC completion"))),
            None => return Some(Err(io::Error::other("SEND_ZC completed without CQE"))),
        };
        if send_result_needs_notification(result, flags) {
            loop {
                if ring.submit_and_wait(1).is_err() {
                    return Some(Err(io::Error::other(
                        "failed waiting for SEND_ZC notification",
                    )));
                }
                let notification = ring.completion().find(|cqe| cqe.user_data() == user_data);
                match notification {
                    Some(cqe) if io_uring::cqueue::notif(cqe.flags()) => break,
                    Some(_) => {
                        return Some(Err(io::Error::other("unexpected SEND_ZC notification CQE")))
                    }
                    None => continue,
                }
            }
        }
        if result < 0 {
            if send_result_allows_copy_fallback(result, offset) {
                SEND_ZC_UNSUPPORTED.store(true, Ordering::Relaxed);
                return None;
            }
            return Some(Err(io::Error::from_raw_os_error(result.saturating_neg())));
        }
        if result == 0 {
            return Some(Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "SEND_ZC wrote zero bytes",
            )));
        }
        offset += result as usize;
    }
    Some(Ok(()))
}

#[cfg(not(all(target_os = "linux", feature = "io-uring")))]
#[inline]
pub(super) fn should_try_send_zc(_len: usize) -> bool {
    false
}

#[cfg(not(all(target_os = "linux", feature = "io-uring")))]
pub(super) fn send_response_zc(_stream: &TcpStream, _bytes: &[u8]) -> Option<io::Result<()>> {
    None
}

pub(super) fn active_backend_name() -> &'static str {
    match ACTIVE_BACKEND.load(Ordering::Relaxed) {
        BACKEND_IO_URING => "io_uring",
        _ => "threaded",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum BackendKind {
    IoUring,
    Threaded,
}

impl BackendKind {
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::IoUring => "io_uring",
            Self::Threaded => "threaded",
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum BackendSelection<T> {
    IoUring(T),
    Threaded { reason: Option<String> },
}

impl<T> BackendSelection<T> {
    pub(super) const fn kind(&self) -> BackendKind {
        match self {
            Self::IoUring(_) => BackendKind::IoUring,
            Self::Threaded { .. } => BackendKind::Threaded,
        }
    }

    pub(super) fn fallback_reason(&self) -> Option<&str> {
        match self {
            Self::IoUring(_) => None,
            Self::Threaded { reason } => reason.as_deref(),
        }
    }
}

pub(super) fn select_backend<T, E>(
    enabled: bool,
    probe: impl FnOnce() -> Result<T, E>,
) -> BackendSelection<T>
where
    E: Display,
{
    if !enabled {
        return BackendSelection::Threaded { reason: None };
    }

    match probe() {
        Ok(backend) => BackendSelection::IoUring(backend),
        Err(error) => BackendSelection::Threaded {
            reason: Some(error.to_string()),
        },
    }
}

#[cfg(all(target_os = "linux", feature = "io-uring"))]
pub(super) fn detect_backend() -> BackendSelection<io_uring::IoUring> {
    select_backend(true, create_ring)
}

#[cfg(not(all(target_os = "linux", feature = "io-uring")))]
pub(super) fn detect_backend() -> BackendSelection<()> {
    select_backend(false, || Ok::<(), io::Error>(()))
}

#[cfg(all(target_os = "linux", feature = "io-uring"))]
fn create_ring() -> io::Result<io_uring::IoUring> {
    use io_uring::{opcode, IoUring, Probe};

    let ring = IoUring::new(256)?;
    let mut probe = Probe::new();
    ring.submitter().register_probe(&mut probe)?;
    if !probe.is_supported(opcode::Accept::CODE) {
        return Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "kernel does not support the io_uring accept opcode",
        ));
    }
    Ok(ring)
}

fn spawn_connection(stream: TcpStream, handler: fn(&mut TcpStream)) {
    std::thread::spawn(move || {
        let mut stream = stream;
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            handler(&mut stream);
        }));
    });
}

pub(super) fn run_threaded(listener: TcpListener, handler: fn(&mut TcpStream)) -> ! {
    ACTIVE_BACKEND.store(0, Ordering::Relaxed);
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => spawn_connection(stream, handler),
            Err(error) => eprintln!("[web] accept error: {error}"),
        }
    }
    unreachable!("TcpListener::incoming() does not terminate while the listener is owned")
}

#[cfg(all(target_os = "linux", feature = "io-uring"))]
fn accept_one(listener: &TcpListener, ring: &mut io_uring::IoUring) -> io::Result<TcpStream> {
    use io_uring::{opcode, types};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::ptr;

    const ACCEPT_USER_DATA: u64 = 0x5344_4741;
    let entry = opcode::Accept::new(
        types::Fd(listener.as_raw_fd()),
        ptr::null_mut(),
        ptr::null_mut(),
    )
    .build()
    .user_data(ACCEPT_USER_DATA);

    {
        let mut submission = ring.submission();
        // SAFETY: the accept SQE contains only the listener fd and null address pointers. The
        // listener remains alive for the full ring loop, and the entry is copied into the SQ.
        unsafe {
            submission.push(&entry).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "io_uring submission queue is full",
                )
            })?;
        }
    }

    ring.submit_and_wait(1)?;
    let completion = ring
        .completion()
        .next()
        .ok_or_else(|| io::Error::other("io_uring accept completed without a CQE"))?;
    if completion.user_data() != ACCEPT_USER_DATA {
        return Err(io::Error::other(
            "unexpected io_uring completion for accept loop",
        ));
    }
    let accepted_fd = completion.result();
    if accepted_fd < 0 {
        return Err(io::Error::from_raw_os_error(accepted_fd.saturating_neg()));
    }

    // SAFETY: a successful Accept CQE returns a newly-owned socket fd. Ownership transfers once
    // into TcpStream, which closes it when dropped.
    Ok(unsafe { TcpStream::from_raw_fd(accepted_fd) })
}

#[cfg(all(target_os = "linux", feature = "io-uring"))]
pub(super) fn run_selected(
    listener: TcpListener,
    selection: BackendSelection<io_uring::IoUring>,
    handler: fn(&mut TcpStream),
) -> ! {
    match selection {
        BackendSelection::IoUring(mut ring) => {
            ACTIVE_BACKEND.store(BACKEND_IO_URING, Ordering::Relaxed);
            eprintln!("[web] io_uring accept backend active");
            loop {
                match accept_one(&listener, &mut ring) {
                    Ok(stream) => spawn_connection(stream, handler),
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) if error.kind() == io::ErrorKind::ConnectionAborted => continue,
                    Err(error) => {
                        eprintln!("[web] io_uring accept failed, falling back to threaded backend: {error}");
                        drop(ring);
                        run_threaded(listener, handler);
                    }
                }
            }
        }
        BackendSelection::Threaded { reason } => {
            if let Some(reason) = reason {
                eprintln!("[web] io_uring unavailable, using threaded backend: {reason}");
            }
            run_threaded(listener, handler)
        }
    }
}

#[cfg(not(all(target_os = "linux", feature = "io-uring")))]
pub(super) fn run_selected(
    listener: TcpListener,
    selection: BackendSelection<()>,
    handler: fn(&mut TcpStream),
) -> ! {
    ACTIVE_BACKEND.store(0, Ordering::Relaxed);
    if let BackendSelection::Threaded {
        reason: Some(reason),
    } = selection
    {
        eprintln!("[web] io_uring unavailable, using threaded backend: {reason}");
    }
    run_threaded(listener, handler)
}

#[cfg(test)]
mod tests {
    use super::{active_backend_name, select_backend, BackendKind, BackendSelection};
    use std::cell::Cell;

    #[cfg(all(target_os = "linux", feature = "io-uring"))]
    #[test]
    fn zero_copy_is_reserved_for_large_response_buffers() {
        assert!(!super::send_zc_eligible(0));
        assert!(!super::send_zc_eligible(1024 * 1024 - 1));
        assert!(super::send_zc_eligible(1024 * 1024));
        assert!(!super::should_try_send_zc(1024 * 1024 - 1));
    }

    #[cfg(all(target_os = "linux", feature = "io-uring"))]
    #[test]
    fn failed_send_with_more_flag_still_requires_notification_drain() {
        assert!(super::send_result_needs_notification(-95, 2));
        assert!(!super::send_result_needs_notification(-95, 0));
    }

    #[cfg(all(target_os = "linux", feature = "io-uring"))]
    #[test]
    fn unsupported_send_only_allows_copy_fallback_before_any_bytes() {
        assert!(super::send_result_allows_copy_fallback(-95, 0));
        assert!(!super::send_result_allows_copy_fallback(-95, 1));
        assert!(!super::send_result_allows_copy_fallback(-32, 0));
    }

    #[cfg(all(target_os = "linux", feature = "io-uring"))]
    #[test]
    fn send_zc_delivers_the_complete_response_bytes() {
        use std::io::Read;
        use std::net::{TcpListener, TcpStream};

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let expected = vec![b'x'; 2 * 1024 * 1024];
        let received = expected.clone();
        let reader = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut bytes = Vec::new();
            stream.read_to_end(&mut bytes).unwrap();
            bytes
        });
        let stream = TcpStream::connect(address).unwrap();
        match super::send_response_zc(&stream, &expected) {
            Some(result) => result.unwrap(),
            None => {
                stream.set_nonblocking(false).unwrap();
                use std::io::Write;
                (&stream).write_all(&expected).unwrap();
            }
        }
        drop(stream);
        assert_eq!(reader.join().unwrap(), received);
    }

    #[test]
    fn disabled_feature_selects_threaded_without_probing() {
        let probed = Cell::new(false);
        let selected = select_backend(false, || {
            probed.set(true);
            Ok::<usize, &'static str>(7)
        });
        assert!(matches!(
            selected,
            BackendSelection::Threaded { reason: None }
        ));
        assert!(!probed.get());
        assert_eq!(active_backend_name(), "threaded");
    }

    #[test]
    fn successful_probe_selects_io_uring_backend() {
        assert_eq!(BackendKind::IoUring.name(), "io_uring");
        assert_eq!(BackendKind::Threaded.name(), "threaded");
        let selected = select_backend(true, || Ok::<usize, &'static str>(7));
        match selected {
            BackendSelection::IoUring(value) => assert_eq!(value, 7),
            BackendSelection::Threaded { .. } => panic!("successful probe must select io_uring"),
        }
    }

    #[test]
    fn failed_probe_selects_threaded_with_reason() {
        let selected = select_backend(true, || Err::<usize, _>("operation not permitted"));
        match selected {
            BackendSelection::Threaded { reason } => {
                assert_eq!(reason.as_deref(), Some("operation not permitted"));
            }
            BackendSelection::IoUring(_) => panic!("failed probe must select threaded backend"),
        }
    }
}
