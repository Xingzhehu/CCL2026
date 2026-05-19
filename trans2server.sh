#!/usr/bin/env bash
set -e

ssh szscpu "mkdir -p /data/250010072/zlh/zlh_ch/CCL2026-MGBIE"
scp -r . szscpu:/data/250010072/zlh/zlh_ch/CCL2026-MGBIE/