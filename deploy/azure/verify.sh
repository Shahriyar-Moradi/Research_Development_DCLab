#!/usr/bin/env bash
# DCLab on Azure, sections 11 and 15: check a running deployment from the outside.
# Read-only: it only sends GET and HEAD requests to the app's public address. It prints no secret.
#   bash deploy/azure/verify.sh https://ca-dclab-app-staging.<id>.<region>.azurecontainerapps.io
set -u

url="${1:-${APP_URL:-}}"
url="${url%/}"
if [ -z "$url" ]; then echo "usage: verify.sh https://<app address>   (or set APP_URL)"; exit 2; fi
host="${url#https://}"
fail=0
check() {  # check <what> <command...>: prints ok or FAIL
  local what="$1"; shift
  if "$@"; then echo "ok    $what"; else echo "FAIL  $what"; fail=1; fi
}
code() { curl -s -o /dev/null -w '%{http_code}' --max-time 60 "$@"; }

check "/healthz answers 200 (the process is up; the first call may wake a scaled-to-zero app)" \
  test "$(code "$url/healthz")" = 200
check "/readyz answers 200 (the database answers and the workspace folder can be written)" \
  test "$(code "$url/readyz")" = 200
echo "      /readyz says: $(curl -s --max-time 30 "$url/readyz")"
check "plain http:// is not served (Container Apps redirects it to https://)" \
  sh -c "c=\$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 'http://$host/healthz'); [ \"\$c\" = 301 ] || [ \"\$c\" = 308 ] || [ \"\$c\" = 307 ] || [ \"\$c\" = 302 ]"
check "the API refuses a request without a session (401 or 403)" \
  sh -c "c=\$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 '$url/api/projects'); [ \"\$c\" = 401 ] || [ \"\$c\" = 403 ]"
check "the page is served with a Content-Security-Policy header" \
  sh -c "curl -sI --max-time 30 '$url/' | grep -qi '^content-security-policy:'"
check "an unknown host name is refused (404 by Container Apps' front door, or 400 by DCLab's host check)" \
  sh -c "c=\$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 -H 'Host: not-this-app.example' '$url/api/config'); [ \"\$c\" = 400 ] || [ \"\$c\" = 404 ]"
auth=$(curl -s --max-time 30 "$url/api/config" | python3 -c "import json,sys; d=json.load(sys.stdin); print((d.get('auth') or {}).get('mode', '?'))" 2>/dev/null || echo "?")
echo "      sign-in mode the server reports: $auth (expected: password at the first check, oidc after section 12)"

exit $fail
