function init(args)
  if #args < 2 then
    error("usage: wrk -s benchmarks/send-zc-post.lua -- /path fixture-file")
  end
  wrk.method = "POST"
  wrk.path = args[1]
  local file = io.open(args[2], "rb")
  if not file then error("cannot open fixture: " .. args[2]) end
  local body = file:read("*a")
  file:close()
  wrk.headers["Content-Type"] = "application/x-www-form-urlencoded"
  wrk.headers["Content-Length"] = tostring(#body)
  request_body = body
  status_counts = {}
end

function request()
  return wrk.format("POST", wrk.path, wrk.headers, request_body)
end

