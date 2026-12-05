#!/bin/sh
# Inject the Slack webhook from the environment at runtime so it never lives in Git or in the image.
set -e
if [ -z "$SLACK_WEBHOOK_URL" ]; then
  echo "WARNING: SLACK_WEBHOOK_URL empty - Slack delivery disabled" >&2
  printf 'http://127.0.0.1:1/disabled' > /tmp/slack_url
else
  printf '%s' "$SLACK_WEBHOOK_URL" > /tmp/slack_url
fi
exec /bin/alertmanager --config.file=/etc/alertmanager/alertmanager.yml --storage.path=/alertmanager "$@"
