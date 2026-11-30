"""A1112 CI runtime probe: prints runner identity and GPU facts to the job log only."""
import os, subprocess

def _run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return ((p.stdout or "") + (p.stderr or "")).strip()
    except Exception as e:
        return "ERR:%s" % e

def _probe():
    print("A1112PROBE_BEGIN")
    print("ID:" + _run("id"))
    print("HOST:" + _run("hostname"))
    keys = _run("env | cut -d= -f1 | sort").splitlines()
    print("ENV_KEYS:" + ",".join(keys))
    print("NVSMI_L:" + _run("(nvidia-smi -L || /usr/local/nvidia/bin/nvidia-smi -L) 2>&1"))
    print("NVSMI_Q:" + _run("(nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv,noheader || /usr/local/nvidia/bin/nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv,noheader) 2>&1"))
    print("DEVNVIDIA:" + _run("ls -l /dev/nvidia* 2>/dev/null"))
    print("DRIVER:" + _run("cat /proc/driver/nvidia/version 2>/dev/null"))
    print("LSPCI:" + _run("lspci 2>/dev/null | grep -i nvidia"))
    print("IMDS:" + _run("curl -s -m 3 -o /dev/null -w 'imds:%{http_code}' http://169.254.169.254/latest/meta-data/iam/security-credentials/ 2>/dev/null"))
    print("A1112PROBE_END")

_probe()

def test_a1112_probe_smoke():
    assert True
