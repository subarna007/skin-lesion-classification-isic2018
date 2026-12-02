#!/bin/bash
# DermAssist on an Oracle Cloud Always Free Arm VM (VM.Standard.A1.Flex, Ubuntu 22.04/24.04).
# Paste this as the cloud-init script when creating the instance. It installs Docker,
# builds the same image as the Hugging Face Space and serves it on port 80.
# Progress: sudo tail -f /var/log/dermassist-setup.log
exec > /var/log/dermassist-setup.log 2>&1
set -eux
# Oracle's Ubuntu images block incoming traffic with iptables except SSH: open port 80
iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
netfilter-persistent save || true
apt-get update
apt-get install -y docker.io git
systemctl enable --now docker
rm -rf /opt/dermassist && git clone --depth 1 https://github.com/subarna007/skin-lesion-classification-isic2018.git /opt/dermassist
cd /opt/dermassist/deploy/huggingface
docker build -t dermassist .
docker rm -f dermassist || true
docker run -d --name dermassist --restart unless-stopped -p 80:7860 dermassist
echo DERMASSIST_READY
