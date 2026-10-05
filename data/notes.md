# Engineering notes — sync service

## Known issues

- Large folders (over 50,000 files) sync slowly on Windows because of the file-watcher API.
- The Android client drops the connection on captive-portal wifi and does not retry.

## Rate limits

| Plan | Requests per minute | Burst |
|---|---|---|
| Starter | 60 | 120 |
| Business | 600 | 1200 |
| Platinum | 3000 | 6000 |

## On-call

The on-call engineer is paged after two consecutive failed health checks, sixty seconds
apart. Escalation goes to the platform lead after fifteen minutes with no acknowledgement.
