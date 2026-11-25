#!/bin/sh
# Install the systemd unit and the orinfer-on/off/status scripts. Leaves the service stopped and NOT
# enabled at boot. Autostart: sudo systemctl enable --now orinfer
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
sudo install -m 644 "$HERE/orinfer.service" /etc/systemd/system/orinfer.service
sudo systemctl daemon-reload
mkdir -p /home/user/tools
install -m 755 "$HERE/bin/orinfer-on" "$HERE/bin/orinfer-off" "$HERE/bin/orinfer-status" /home/user/tools/
echo "installed /etc/systemd/system/orinfer.service and /home/user/tools/orinfer-{on,off,status}"
echo "service: $(systemctl is-active orinfer || true), boot: $(systemctl is-enabled orinfer || true)"
