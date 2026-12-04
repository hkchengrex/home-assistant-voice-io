"""Create (optional) and update a Drama 3 Japanese Space with the batch extension."""

import argparse
from pathlib import Path

UPSTREAM_SPACE = "Aratako/Drama-3-Japanese-Demo"
UPSTREAM_REVISION = "98c2982775e900ec6fc6966b887dc9d1159782fb"
SPACE_FILES = (
    "app.py", "batch_api.py", "batched_generate.py", "decode_kernels.py", "requirements.txt",
)


def main():
    from huggingface_hub import CommitOperationAdd, HfApi, set_client_factory
    import httpx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--space", default="hkchengrex/Drama-3-Japanese")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--create", action="store_true",
        help="duplicate the pinned upstream demo as a new private ZeroGPU Space",
    )
    group.add_argument("--expected-revision", help="current Space commit, from inspection")
    args = parser.parse_args()
    # Retry connection establishment only, not ambiguous commit POST responses.
    set_client_factory(lambda: httpx.Client(
        transport=httpx.HTTPTransport(retries=3), timeout=60, follow_redirects=True
    ))
    api = HfApi()
    api.whoami()  # Require an existing local login; never embed credentials.
    if args.create:
        if api.space_info(UPSTREAM_SPACE).sha != UPSTREAM_REVISION:
            raise SystemExit("The upstream demo changed; review it and update UPSTREAM_REVISION.")
        api.duplicate_space(
            from_id=UPSTREAM_SPACE, to_id=args.space, private=True,
            hardware="zero-a10g", exist_ok=False,
        )
    current = api.space_info(args.space).sha
    if not args.create and current != args.expected_revision:
        raise SystemExit("Space changed since inspection; review it before deploying.")
    directory = Path(__file__).resolve().parent
    commit = api.create_commit(
        repo_id=args.space, repo_type="space", parent_commit=current,
        commit_message="Deploy batched synthesis and platform-compatible requirements",
        operations=[
            CommitOperationAdd(path_in_repo=name, path_or_fileobj=directory / name)
            for name in SPACE_FILES
        ],
    )
    print(commit.oid)
    print(commit.commit_url)


if __name__ == "__main__":
    main()
