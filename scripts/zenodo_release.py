#!/usr/bin/env python3
"""
Publish a release as a new version of the book's Zenodo record, with files attached.

Zenodo's GitHub integration archives only the source zip; this script uploads
the release PDFs as well, through the Zenodo deposit API. It creates a new
version of the concept record (so the all-versions DOI stays the same),
replaces the files carried over from the previous version, sets the metadata
from .zenodo.json with the version and date of this release, and publishes.

Usage:
    ZENODO_TOKEN=... python scripts/zenodo_release.py --version 1.1.4 dist/*.pdf dist/*.zip
    --draft     stop before publishing, to inspect the draft on zenodo.org
ZENODO_URL selects another instance, e.g. https://sandbox.zenodo.org with a sandbox
record id in --concept. The token needs the deposit:write and deposit:actions scopes.
Standard library only, so the workflow needs no installs.
"""
import argparse
import datetime
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONCEPT = "24045871"          # concept record: 10.5281/zenodo.24045871 resolves to the latest version


class ApiError(Exception):
    def __init__(self, method, url, code, text):
        super().__init__(f"{method} {url} -> {code}\n{text}")
        self.code = code


def api(method, url, token, body=None, data=None, content_type="application/json", fatal=True):
    if body is not None:
        data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method,
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": content_type,
                                          "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            raw = r.read()
    except urllib.error.HTTPError as e:
        err = ApiError(method, url, e.code, e.read().decode(errors='replace'))
        if fatal:
            sys.exit(str(err))
        raise err
    return json.loads(raw) if raw else None


def new_draft(base, latest_id, concept, token):
    """The draft of a new version. Zenodo keeps one draft per record and hands back an
    existing one; a draft left over from a failed run can have a bucket that refuses
    uploads, so a stale draft is deleted and a fresh one created."""
    started = datetime.datetime.now(datetime.timezone.utc)
    # A draft with a half-uploaded file blocks newversion itself ("Please remove all
    # files first"), so unpublished drafts of this record are deleted up front.
    for d in api("GET", f"{base}/api/deposit/depositions?status=draft&size=100", token) or []:
        if str(d.get("conceptrecid")) == str(concept) and not d.get("submitted"):
            print(f"deleting unpublished draft {d['id']} (created {d.get('created')})", flush=True)
            api("DELETE", f"{base}/api/deposit/depositions/{d['id']}", token)
    for _ in range(2):
        nv = api("POST", f"{base}/api/deposit/depositions/{latest_id}/actions/newversion", token)
        draft = api("GET", nv["links"]["latest_draft"], token)
        created = datetime.datetime.fromisoformat(draft["created"].replace("Z", "+00:00"))
        if created.tzinfo is None:
            created = created.replace(tzinfo=datetime.timezone.utc)
        if started - created < datetime.timedelta(minutes=5):
            return draft
        print(f"deleting stale draft {draft['id']} (created {draft['created']})")
        api("DELETE", f"{base}/api/deposit/depositions/{draft['id']}", token)
    sys.exit("could not get a fresh draft")


def upload_rdm(base, draft_id, token, path):
    """The same file through the InvenioRDM draft-files API, which Zenodo also serves:
    register the key, send the content, commit."""
    files = f"{base}/api/records/{draft_id}/draft/files"
    api("POST", files, token, body=[{"key": path.name}], fatal=False)
    try:
        api("PUT", f"{files}/{path.name}/content", token, data=path.read_bytes(),
            content_type="application/octet-stream", fatal=False)
    except ApiError as e:
        # The content may have been stored all the same (zenodo-rdm#1413): commit
        # anyway and let the file's status decide.
        print(f"  content upload: {e.code}; committing anyway", flush=True)
    try:
        api("POST", f"{files}/{path.name}/commit", token, fatal=False)
    except ApiError as e:
        print(f"  commit: {e.code}", flush=True)
    entry = api("GET", f"{files}/{path.name}", token, fatal=False)
    status, size = entry.get("status"), entry.get("size")
    print(f"  file status: {status}, size {size}", flush=True)
    if status != "completed" or size != path.stat().st_size:
        raise ApiError("GET", f"{files}/{path.name}", 500, f"upload not completed: {entry}")


def upload(base, draft, token, path, attempts=3):
    """Legacy bucket upload, retried on server errors; then the InvenioRDM files API."""
    url = f"{draft['links']['bucket']}/{path.name}"
    for i in range(attempts):
        try:
            return api("PUT", url, token, data=path.read_bytes(),
                       content_type="application/octet-stream", fatal=False)
        except ApiError as e:
            if e.code < 500:
                sys.exit(str(e))
            print(f"  bucket upload: {e.code}", flush=True)
            if i < attempts - 1:
                time.sleep(30 * 2 ** i)
    print("  trying the draft-files API", flush=True)
    try:
        upload_rdm(base, draft["id"], token, path)
    except ApiError as e:
        sys.exit(str(e))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--version", required=True, help="e.g. 1.1.4 (no leading v)")
    p.add_argument("--concept", default=CONCEPT)
    p.add_argument("--draft", action="store_true", help="do not publish")
    p.add_argument("--skip-if-published", action="store_true",
                   help="exit quietly if Zenodo already has this version (for scheduled runs)")
    args = p.parse_args()
    token = os.environ.get("ZENODO_TOKEN") or sys.exit("ZENODO_TOKEN is not set")
    base = os.environ.get("ZENODO_URL", "https://zenodo.org").rstrip("/")
    for f in args.files:
        if not f.is_file():
            sys.exit(f"missing file: {f}")

    latest = api("GET", f"{base}/api/records/{args.concept}/versions/latest", token)
    print(f"latest version: {latest['id']} ({latest.get('metadata', {}).get('version')})")
    if latest.get("metadata", {}).get("version") == args.version:
        if args.skip_if_published:
            print(f"version {args.version} is already on Zenodo; nothing to do")
            return
        sys.exit(f"version {args.version} is already published on Zenodo")
    draft = new_draft(base, latest["id"], args.concept, token)
    dep = f"{base}/api/deposit/depositions/{draft['id']}"
    print(f"draft: {draft['id']}")

    # A new version starts with the previous version's files; replace them.
    for f in draft.get("files", []):
        api("DELETE", f"{dep}/files/{f['id']}", token)
    for f in args.files:
        print(f"uploading {f.name} ({f.stat().st_size / 1e6:.1f} MB)", flush=True)
        upload(base, draft, token, f)

    meta = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    meta.update(version=args.version, publication_date=datetime.date.today().isoformat())
    api("PUT", dep, token, body={"metadata": meta})

    if args.draft:
        print(f"draft left unpublished: {draft['links'].get('html', dep)}")
        return
    pub = api("POST", f"{dep}/actions/publish", token)
    print(f"published: https://doi.org/{pub['doi']}  ({pub['links'].get('html', '')})")


if __name__ == "__main__":
    main()
