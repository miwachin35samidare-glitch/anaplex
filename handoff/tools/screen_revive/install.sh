#!/bin/bash
# 入れる：sudo bash install.sh ／ 外す：sudo bash install.sh remove
set -eu
if [ "${1:-}" = remove ]; then systemctl disable --now screen-revive.timer 2>/dev/null || true; rm -f /etc/systemd/system/screen-revive.{service,timer} /usr/local/sbin/screen-revive; systemctl daemon-reload; echo "外しました"; exit 0; fi
install -o root -g root -m 755 "$(dirname "$0")/screen-revive" /usr/local/sbin/screen-revive
cat > /etc/systemd/system/screen-revive.service <<'U'
[Unit]
Description=画面が死んでいて GPU の計算が終わっていたら 画面を起こす
[Service]
Type=oneshot
ExecStart=/usr/local/sbin/screen-revive
KillMode=process
TimeoutStartSec=300
U
cat > /etc/systemd/system/screen-revive.timer <<'U'
[Unit]
Description=2分おきに 画面が生きているかを見る
[Timer]
OnBootSec=3min
OnUnitInactiveSec=2min
[Install]
WantedBy=timers.target
U
systemctl daemon-reload
if /usr/local/sbin/screen-revive --test; then systemctl enable --now screen-revive.timer; echo "⇒ 動かしました（2分おき）。記録は /var/log/screen-revive.log"
else systemctl disable --now screen-revive.timer 2>/dev/null || true; echo "⇒ 生きている画面を 生きていると確かめられなかったので、動かしていません。ここまでの字を貼ってください"; fi
