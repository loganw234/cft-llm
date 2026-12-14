"""Reusable RunPod GraphQL CLI for inspecting GPUs, deploying, checking SSH, and terminating pods.

Reads `RUNPOD_API_KEY` from the environment or `--env-file` (default:
`$CFT_LLM_WORK_DIR/.runpod.env`, outside the git repo). Never prints or stores secrets.

Examples:
    python scripts/cloud/runpod_ops.py public-catalog
    python scripts/cloud/runpod_ops.py catalog
    python scripts/cloud/runpod_ops.py deploy --gpu-id "NVIDIA H200 NVL" --cloud-type SECURE --vol-gb 140
    python scripts/cloud/runpod_ops.py status --pod-id <POD_ID>
    python scripts/cloud/runpod_ops.py terminate --pod-id <POD_ID>
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import urllib.request

API_URL = "https://api.runpod.io/graphql"


def _default_env_file() -> Path:
    work_dir = Path(os.environ.get("CFT_LLM_WORK_DIR", "/root/cft-llm-work"))
    return work_dir / ".runpod.env"


def _default_ssh_pub_key() -> Path:
    for cand in (Path.home() / ".ssh" / "id_ed25519.pub", Path.home() / ".ssh" / "id_rsa.pub"):
        if cand.exists():
            return cand
    return Path.home() / ".ssh" / "id_ed25519.pub"


def _load_key(env_file: Path) -> str:
    if os.environ.get("RUNPOD_API_KEY"):
        return os.environ["RUNPOD_API_KEY"].strip()
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            if "=" in line:
                k, v = line.split("=", 1)
                if k.strip() == "RUNPOD_API_KEY":
                    return v.strip().strip('"').strip("'")
            else:
                return line.strip().strip('"').strip("'")
    raise RuntimeError(f"RUNPOD_API_KEY not found in environment or {env_file}")


def gql(query: str, variables: dict | None = None, *, auth: bool = True, env_file: Path | None = None) -> dict:
    body: dict = {"query": query}
    if variables is not None:
        body["variables"] = variables
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "curl/8.5.0",
    }
    if auth:
        headers["Authorization"] = f"Bearer {_load_key(env_file or _default_env_file())}"
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if "errors" in data:
        raise RuntimeError(f"RunPod GraphQL error: {data['errors']}")
    return data["data"]


def _print_gpu_table(gts: list[dict]) -> None:
    interesting = [
        g for g in gts
        if any(
            k in (g.get("displayName") or "")
            for k in ("A100", "H100", "H200", "B200", "B300", "5090", "L40", "4090", "PRO 6000")
        )
    ]
    for g in sorted(
        interesting,
        key=lambda x: ((x.get("lowestPrice") or {}).get("uninterruptablePrice") or x.get("securePrice") or 999),
    ):
        lp = g.get("lowestPrice") or {}
        print(
            f"  {g['displayName']:26s} | {str(g['memoryInGb']):>3s}GB | "
            f"sec=${str(g.get('securePrice')):>5s} com=${str(g.get('communityPrice')):>5s} | "
            f"low=${str(lp.get('uninterruptablePrice')):>5s} | stock={str(lp.get('stockStatus')):<8s} | id={g['id']}"
        )


def cmd_public_catalog() -> int:
    q = """
    query {
      gpuTypes {
        id displayName memoryInGb securePrice communityPrice
        lowestPrice(input: {gpuCount: 1}) { uninterruptablePrice stockStatus }
      }
    }
    """
    d = gql(q, auth=False)
    print("GPU Offerings (1x GPU):")
    _print_gpu_table(d["gpuTypes"])
    return 0


def cmd_catalog(env_file: Path) -> int:
    q = """
    query {
      myself {
        clientBalance currentSpendPerHr pubKey
        pods {
          id name desiredStatus costPerHr
          machine { gpuDisplayName }
          runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } }
        }
      }
      gpuTypes {
        id displayName memoryInGb securePrice communityPrice
        lowestPrice(input: {gpuCount: 1}) { uninterruptablePrice stockStatus }
      }
    }
    """
    d = gql(q, auth=True, env_file=env_file)
    me = d["myself"]
    has_ssh = bool((me.get("pubKey") or "").strip())
    print(f"Balance: ${me.get('clientBalance')} | Spend/hr: ${me.get('currentSpendPerHr')} | SSH key configured: {has_ssh}")
    pods = me.get("pods") or []
    print(f"Active pods: {len(pods)}")
    for p in pods:
        print("  POD:", json.dumps(p))
    print("\nGPU Offerings (1x GPU):")
    _print_gpu_table(d["gpuTypes"])
    return 0


def cmd_deploy(
    gpu_id: str,
    cloud_type: str,
    image: str,
    name: str,
    vol_gb: int,
    container_gb: int,
    ssh_pub_key: Path,
    env_file: Path,
) -> int:
    if not ssh_pub_key.exists():
        raise FileNotFoundError(f"SSH public key not found: {ssh_pub_key}")
    pub_key = ssh_pub_key.read_text(encoding="utf-8").strip()
    q = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name desiredStatus imageName costPerHr machineId
        machine { gpuDisplayName podHostId }
      }
    }
    """
    variables = {
        "input": {
            "cloudType": cloud_type,
            "gpuCount": 1,
            "volumeInGb": vol_gb,
            "containerDiskInGb": container_gb,
            "minVcpuCount": 8,
            "minMemoryInGb": 32,
            "gpuTypeId": gpu_id,
            "name": name,
            "imageName": image,
            "ports": "22/tcp",
            "volumeMountPath": "/workspace",
            "startSsh": True,
            "supportPublicIp": True,
            "env": [{"key": "PUBLIC_KEY", "value": pub_key}],
        }
    }
    d = gql(q, variables, auth=True, env_file=env_file)
    print(json.dumps(d["podFindAndDeployOnDemand"], indent=2))
    return 0


def cmd_status(pod_id: str, env_file: Path) -> int:
    q = """
    query($id: String!) {
      pod(input: {podId: $id}) {
        id name desiredStatus costPerHr lastStatusChange
        machine { gpuDisplayName }
        runtime {
          uptimeInSeconds
          gpus { id gpuUtilPercent memoryUtilPercent }
          ports { ip isIpPublic privatePort publicPort type }
        }
      }
    }
    """
    d = gql(q, {"id": pod_id}, auth=True, env_file=env_file)
    pod = d["pod"]
    print(json.dumps(pod, indent=2))
    ports = ((pod or {}).get("runtime") or {}).get("ports") or []
    for port in ports:
        if port.get("isIpPublic") and port.get("privatePort") == 22:
            print(f"\nSSH: ssh root@{port['ip']} -p {port['publicPort']}")
            print(f"SCP: scp -P {port['publicPort']} <local_file> root@{port['ip']}:/workspace/")
    return 0


def cmd_terminate(pod_id: str, env_file: Path) -> int:
    q = """
    mutation($id: String!) {
      podTerminate(input: {podId: $id})
    }
    """
    d = gql(q, {"id": pod_id}, auth=True, env_file=env_file)
    print("Terminated:", pod_id, d)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="RunPod pod lifecycle helper for cft-llm cloud runs.")
    p.add_argument("--env-file", default=str(_default_env_file()), help="Path to .runpod.env with RUNPOD_API_KEY.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("public-catalog", help="List live RunPod GPU pricing/stock without auth.")
    sub.add_parser("catalog", help="Show account balance, active pods, and live GPU catalog.")

    pd = sub.add_parser("deploy", help="Deploy a 1x GPU pod with exposed TCP SSH.")
    pd.add_argument("--gpu-id", required=True, help="Exact RunPod gpuTypeId (e.g. 'NVIDIA H200 NVL').")
    pd.add_argument("--cloud-type", default="SECURE", choices=("SECURE", "COMMUNITY", "ALL"))
    pd.add_argument("--image", default="runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04")
    pd.add_argument("--name", default="cft-llm-cloud")
    pd.add_argument("--vol-gb", type=int, default=140)
    pd.add_argument("--container-gb", type=int, default=40)
    pd.add_argument("--ssh-pub-key", default=str(_default_ssh_pub_key()))

    ps = sub.add_parser("status", help="Inspect pod status, GPU utilization, and public SSH endpoint.")
    ps.add_argument("--pod-id", required=True)

    pt = sub.add_parser("terminate", help="Terminate pod immediately to stop billing.")
    pt.add_argument("--pod-id", required=True)

    args = p.parse_args(argv)
    env_file = Path(args.env_file)
    if args.cmd == "public-catalog":
        return cmd_public_catalog()
    if args.cmd == "catalog":
        return cmd_catalog(env_file)
    if args.cmd == "deploy":
        return cmd_deploy(
            args.gpu_id,
            args.cloud_type,
            args.image,
            args.name,
            args.vol_gb,
            args.container_gb,
            Path(args.ssh_pub_key),
            env_file,
        )
    if args.cmd == "status":
        return cmd_status(args.pod_id, env_file)
    if args.cmd == "terminate":
        return cmd_terminate(args.pod_id, env_file)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
