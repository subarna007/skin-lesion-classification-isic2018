#!/usr/bin/env bash
# Run in Oracle Cloud Shell (already signed in):
#   curl -sL https://raw.githubusercontent.com/subarna007/skin-lesion-classification-isic2018/main/deploy/oracle/retry_launch.sh | bash
# Creates (once) a VCN with a public subnet that allows HTTP, then keeps trying to launch an
# Always Free Arm VM (VM.Standard.A1.Flex, 2 OCPU / 12 GB) until capacity is available.
# The VM installs and starts DermAssist on port 80 by itself (deploy/oracle/cloud-init.sh).
set -uo pipefail
C="${OCI_TENANCY:?run this in Oracle Cloud Shell}"   # root compartment = tenancy
NAME=dermassist
q() { oci "$@" 2>/dev/null; }

AD=$(q iam availability-domain list -c "$C" --query 'data[0].name' --raw-output)
echo "availability domain: $AD"

VCN=$(q network vcn list -c "$C" --display-name ${NAME}-vcn --query 'data[0].id' --raw-output)
if [ -z "$VCN" ] || [ "$VCN" = "null" ]; then
  echo "creating network"
  VCN=$(oci network vcn create -c "$C" --display-name ${NAME}-vcn --cidr-blocks '["10.0.0.0/16"]' \
        --dns-label derma --wait-for-state AVAILABLE --query 'data.id' --raw-output)
  IGW=$(oci network internet-gateway create -c "$C" --vcn-id "$VCN" --is-enabled true \
        --display-name ${NAME}-igw --wait-for-state AVAILABLE --query 'data.id' --raw-output)
  RT=$(oci network vcn get --vcn-id "$VCN" --query 'data."default-route-table-id"' --raw-output)
  oci network route-table update --rt-id "$RT" --force \
      --route-rules "[{\"destination\":\"0.0.0.0/0\",\"destinationType\":\"CIDR_BLOCK\",\"networkEntityId\":\"$IGW\"}]" >/dev/null
  SL=$(oci network vcn get --vcn-id "$VCN" --query 'data."default-security-list-id"' --raw-output)
  oci network security-list update --security-list-id "$SL" --force \
      --egress-security-rules '[{"destination":"0.0.0.0/0","protocol":"all","isStateless":false}]' \
      --ingress-security-rules '[{"source":"0.0.0.0/0","protocol":"6","isStateless":false,"tcpOptions":{"destinationPortRange":{"min":22,"max":22}}},
                                 {"source":"0.0.0.0/0","protocol":"6","isStateless":false,"tcpOptions":{"destinationPortRange":{"min":80,"max":80}}},
                                 {"source":"0.0.0.0/0","protocol":"6","isStateless":false,"tcpOptions":{"destinationPortRange":{"min":443,"max":443}}}]' >/dev/null
  oci network subnet create -c "$C" --vcn-id "$VCN" --cidr-block 10.0.0.0/24 --display-name ${NAME}-subnet \
      --dns-label web --wait-for-state AVAILABLE >/dev/null
fi
SUBNET=$(q network subnet list -c "$C" --vcn-id "$VCN" --display-name ${NAME}-subnet --query 'data[0].id' --raw-output)
echo "subnet: $SUBNET"

IMG=$(q compute image list -c "$C" --operating-system "Canonical Ubuntu" --operating-system-version "22.04" \
      --shape VM.Standard.A1.Flex --sort-by TIMECREATED --sort-order DESC --limit 1 --query 'data[0].id' --raw-output)
echo "image: $IMG"

printf '#!/bin/bash\ncurl -sL https://raw.githubusercontent.com/subarna007/skin-lesion-classification-isic2018/main/deploy/oracle/cloud-init.sh | bash\n' > /tmp/userdata.sh

EXISTING=$(q compute instance list -c "$C" --display-name $NAME --lifecycle-state RUNNING --query 'data[0].id' --raw-output)
if [ -n "$EXISTING" ] && [ "$EXISTING" != "null" ]; then echo "instance already running: $EXISTING"; exit 0; fi

n=0
while true; do
  n=$((n+1))
  OUT=$(oci compute instance launch -c "$C" --availability-domain "$AD" --display-name $NAME \
        --shape VM.Standard.A1.Flex --shape-config '{"ocpus":2,"memoryInGBs":12}' \
        --image-id "$IMG" --subnet-id "$SUBNET" --assign-public-ip true \
        --user-data-file /tmp/userdata.sh --wait-for-state RUNNING 2>&1)
  if echo "$OUT" | grep -q '"lifecycle-state": "RUNNING"'; then
    ID=$(echo "$OUT" | grep -m1 '"id": "ocid1.instance' | sed 's/.*"\(ocid1[^"]*\)".*/\1/')
    IP=$(oci compute instance list-vnics --instance-id "$ID" --query 'data[0]."public-ip"' --raw-output)
    echo "LAUNCHED after $n tries. Public IP: $IP"
    echo "DermAssist builds itself in ~15 min, then opens at http://$IP"
    exit 0
  fi
  echo "$(date +%H:%M:%S) try $n: $(echo "$OUT" | grep -o 'Out of host capacity\|Out of capacity[^"]*\|LimitExceeded\|"message": "[^"]*"' | head -1)"
  sleep 60
done
