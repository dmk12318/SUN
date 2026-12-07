"""Write refreshed ChatGPT credentials back to a GitHub Actions secret.

The plan-usage refresh token rotates on every refresh and reuse of a stale
token is a terminal error, so each cloud run MUST persist the updated
credentials.json back to the single secret store. Uses the GitHub sealed-box
protocol (libsodium via PyNaCl). Never prints credential content.

Usage:
    python scripts/update_chatgpt_secret.py \
        --repo OWNER/REPO --secret SECRET_NAME --file PATH
Token: GH_SECRETS_PAT environment variable (classic PAT, repo scope).
"""

import argparse
import base64
import os
import sys

import httpx
from nacl.public import PublicKey, SealedBox


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="OWNER/REPO")
    parser.add_argument("--secret", required=True, help="Actions secret name")
    parser.add_argument("--file", required=True, help="File whose bytes become the secret value")
    args = parser.parse_args()

    token = os.environ.get("GH_SECRETS_PAT", "").strip()
    if not token:
        print("GH_SECRETS_PAT is missing; cannot write back credentials", file=sys.stderr)
        sys.exit(2)

    with open(args.file, "rb") as handle:
        value = handle.read()
    if not value.strip():
        print(f"Refusing to write empty secret from {args.file}", file=sys.stderr)
        sys.exit(2)

    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    base = f"https://api.github.com/repos/{args.repo}/actions/secrets"
    key_response = httpx.get(f"{base}/public-key", headers=headers, timeout=30)
    key_response.raise_for_status()
    public_key = key_response.json()

    sealed = SealedBox(PublicKey(base64.b64decode(public_key["key"]))).encrypt(value)
    put_response = httpx.put(
        f"{base}/{args.secret}",
        headers=headers,
        json={
            "encrypted_value": base64.b64encode(sealed).decode("ascii"),
            "key_id": public_key["key_id"],
        },
        timeout=30,
    )
    put_response.raise_for_status()
    print(f"secret {args.secret} updated (HTTP {put_response.status_code})")


if __name__ == "__main__":
    main()
