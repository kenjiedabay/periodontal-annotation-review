"""Operator-only account provisioning. Tokens are printed once, hashes stored.

Run locally; never expose this command as an unauthenticated HTTP endpoint.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import uuid


PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / 'datasets/review/expert_validation_v1'
CREDENTIALS = PROJECT / 'datasets/review/expert_validation_credentials.json'


def safe(value: str) -> str:
    if not re.fullmatch(r'[A-Za-z0-9_-]{2,80}', value):
        raise ValueError('Account code must contain 2-80 letters, numbers, underscores, or hyphens')
    return value


def atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{uuid.uuid4().hex}.tmp')
    with temporary.open('x', encoding='utf-8') as output:
        json.dump(data, output, ensure_ascii=False, indent=2)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)


@contextmanager
def transaction():
    """Use the application's credential-store lock without importing its ML stack."""
    ROOT.mkdir(parents=True, exist_ok=True)
    lock = ROOT / '.write.lock'
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError('Credential store is busy. Retry after the other operation completes.') from error
    try:
        os.write(fd, str(os.getpid()).encode())
        yield
    finally:
        os.close(fd)
        lock.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--local', action='store_true', help='Create a local account without an access token')
    parser.add_argument('--code', required=True)
    parser.add_argument('--role', choices=['researcher', 'reviewer', 'adjudicator'], action='append', required=True)
    parser.add_argument('--qualified', action='store_true', help='Operator has verified dental qualification and authorization')
    parser.add_argument('--qualification', default='', help='Optional authorized professional qualification; omit personal identifiers')
    parser.add_argument('--display-name', default='', help='Expert name shown in the local reviewer selector')
    parser.add_argument('--expert-quiz', action='store_true', help='Allow this reviewer token to open the frozen local expert-validation quiz remotely')
    args = parser.parse_args()
    try:
        safe(args.code)
    except ValueError as error:
        parser.error(str(error))
    if 'researcher' in args.role and len(set(args.role)) > 1:
        parser.error('Researcher and blinded expert accounts must be separate')
    if any(r in args.role for r in ('reviewer', 'adjudicator')) and not args.qualified:
        parser.error('Verify expert qualifications before provisioning an expert role')
    if 'reviewer' in args.role and not args.display_name.strip():
        parser.error('Reviewer provisioning requires --display-name for the expert selector')
    if args.expert_quiz and 'reviewer' not in args.role:
        parser.error('--expert-quiz requires the reviewer role')
    with transaction():
        data = json.loads(CREDENTIALS.read_text(encoding='utf-8')) if CREDENTIALS.exists() else {'schema_version': 1, 'accounts': []}
        if any(a['code'] == args.code for a in data['accounts']):
            parser.error('Account already exists; use a new code. No existing credential was overwritten.')
        token = None if args.local else secrets.token_urlsafe(36)
        data['accounts'].append({'code': args.code, 'roles': sorted(set(args.role)), 'qualified': args.qualified,
                                 'qualification': args.qualification, 'display_name': args.display_name.strip(),
                                 'expert_quiz': args.expert_quiz,
                                 'token_sha256': hashlib.sha256(token.encode()).hexdigest() if token else None})
        atomic_json(CREDENTIALS, data)
    print(f'Local account ready: {args.code}' if args.local else f'Account: {args.code}\nAccess token (share privately with this user): {token}')


if __name__ == '__main__':
    main()
