---
name: release-cut
description: Cut and ship a TorchRec release (release branch, release CI, rc tag, release notes, promotion to download.pytorch.org, PyPI upload, GitHub release). Use when preparing, cutting, validating or publishing a TorchRec release.
---

# TorchRec Release Cut Instructions

> Meta-internal steps (the version bump on main, internal wheel validation, the internal announcement, contacts) are in the internal `release-cut-internal` skill, which is not part of the open-source repo.

## Step 1 — Switch to a Local Machine

Run these instructions from a machine with direct access to GitHub, since you'll be pushing branches and tags and triggering workflows.

### GitHub access (one-time setup)

- The `gh` token needs the `workflow` scope, because the release branch changes files under `.github/workflows/` (pushes that touch them are rejected with 403 otherwise). Have the user run, in their own terminal:
  ```bash
  gh auth refresh -h github.com -s workflow
  gh auth setup-git   # so git push uses the gh token instead of an old keychain credential
  ```
- Commits must use the user's **GitHub no-reply email** (`<id>+<login>@users.noreply.github.com`, shown at https://github.com/settings/emails). A private work email is rejected with `GH007: Your push would publish a private email address`. Set it for the release worktree only:
  ```bash
  git config extensions.worktreeConfig true
  git config --worktree user.email "<id>+<login>@users.noreply.github.com"
  ```
  The same email also keeps EasyCLA green on the pytorch/test-infra PR in Step 14.
- Older clones may still have `origin` pointing at `pytorch/torchrec`. Push to `https://github.com/meta-pytorch/torchrec.git` explicitly.

### Public actions need explicit approval

Pushing branches or tags, triggering workflows that upload (rc tags, Step 15), opening PRs, publishing the GitHub release and posting are all public. Claude can run them once access is set up, but only after the user explicitly approves **each** action, with the exact command shown first. Approval for one action does not cover the next.

## Step 2 — Clone / Navigate to the Repo

Navigate to the TorchRec repo at `~/local/torchrec`. If the directory doesn't exist, clone it first:

```bash
git clone https://github.com/meta-pytorch/torchrec/ ~/local/torchrec
cd ~/local/torchrec
```

## Step 3 — Fetch Latest and Check Branches

Fetch the latest info from GitHub and check existing branches:

```bash
git fetch --all
git branch -a
```

This ensures you see the most up-to-date remote branches before determining the next version.

## Step 4 — Confirm Release Details with User/Admin

Confirm with the user/admin:

- **Release cut date (range)** — when the cut should happen.
- **Version number** — typically the next increment from the highest existing release branch. For example, if the latest is `v1.4.0`, the next release would be `v1.5.0`. TorchRec `1.X` pairs with torch `2.(X+5)` and fbgemm-gpu `1.X`.

**Timing.** TorchRec usually cuts within about a week of the paired torch release on PyPI, and is gated on FBGEMM. Before cutting, check FBGEMM's status:

- Release branch and tags: https://github.com/pytorch/FBGEMM/tags (`v1.X.0-rc<N>`, then `v1.X.0`)
- Test-channel wheels and their CUDA variants: https://download.pytorch.org/whl/test/fbgemm-gpu/
- PyPI: https://pypi.org/project/fbgemm-gpu/#files (FBGEMM's PyPI upload can lag or be incomplete)

**CUDA versions.** Pick TorchRec's CUDA set as the overlap of:

- torch's CUDA sets in test-infra `tools/scripts/generate_binary_build_matrix.py` on the torch release branch (the test-channel set, the release-channel set, and `STABLE`, the PyPI build), and
- the CUDA variants FBGEMM actually ships.

Example for v1.10.0: torch 2.15 had test = 13.0/13.2/13.4, release = 13.2/13.4, PyPI = 13.2. FBGEMM 1.10.0 shipped cu130 and cu132 (cu132 only arrived with its final tag), so TorchRec shipped cpu, cu130 and cu132, with the PyPI check on 13.2. Ask the FBGEMM team early if their CUDA set doesn't cover torch's PyPI version.

## Step 5 — Find the Last Commit for the Cut

Find the last commit on or before the release cut date:

```bash
git log --oneline --before="<cut_date_plus_1_day>" -10
```

Identify the correct commit (no later than the cut date unless the user updates it).

Before settling on a commit, scan the window for known regressions and their backouts. Example: for v1.10.0, ae129eb4 (sequence all2all, on by default) caused a sparse-data-dist peak-memory regression. The cut moved to 424474e8 (#5134), the commit that fully backed it out, instead of cutting before it.

Also provide the user a link to visually confirm commits in the browser:

```
https://github.com/meta-pytorch/torchrec/commits/main/?since=<cut_date_minus_1_week>&until=<cut_date_plus_1_week>
```

**Example for v1.5.0 (cut date 01/25/2026):**
- Command: `git log --oneline --before="2026-01-26" -10`
- Last commit: `b80a7ab9` (`#3689`)
- Browser link: https://github.com/meta-pytorch/torchrec/commits/main/?since=2026-01-17&until=2026-01-31

## Step 6 — Create the Release Branch

After confirming with the user, create a local release branch from the identified commit and switch to it:

```bash
git checkout -b release/<version> <commit_hash>
```

**Example:** `git checkout -b release/v1.5.0 b80a7ab9`

## Step 7 — Push the Branch to GitHub

Push the release branch to the remote:

```bash
git push https://github.com/meta-pytorch/torchrec.git release/<version>
```

**Example:** `git push https://github.com/meta-pytorch/torchrec.git release/v1.5.0`

A branch push runs the wheel build as a dry run only. Nothing is uploaded until an rc tag is pushed (Step 11).

## Step 8 — Bump Main Branch to Next Version

Bump `version.txt` on `main` to the next pre-release version, e.g. `1.5.0a0` → `1.6.0a0` for the v1.5.0 release, through the normal contribution flow for `main`. It's safe to land as soon as the release branch exists, because the branch already has its own `version.txt`.

Afterwards, confirm `main` shows the new version: `curl -s https://raw.githubusercontent.com/meta-pytorch/torchrec/main/version.txt`. (`a0` is the PEP 440 "alpha 0" pre-release marker, so nightlies such as `1.6.0a0+<sha>` always sort below the final `1.6.0`.)

## Step 9 — Bump the Version and Configure Release CI on the Release Branch

### 9.1 — Bump the version

Update `version.txt` from the pre-release version to the release version:

```
# Before (pre-release):
1.5.0a0

# After (release):
1.5.0
```

Commit the change with the message `update the release version to V<version>`.

### 9.2 — Configure release CI

Every release branch needs one setup commit that points CI at the paired torch/fbgemm release (v1.9: 6697c11d; v1.10: 513a84a2, 062e8a21, 790eec01, 2e58321d). Check each file:

| File | Change |
|---|---|
| `.github/scripts/validate_binaries.sh` | Pin `torch==2.(X+5).0`. Map every shipped CUDA version (`13.2` → `cu132`, …). Point the PyPI re-check (`MATRIX_GPU_ARCH_VERSION != '<ver>'`) at torch's PyPI (`STABLE`) CUDA version. |
| `.github/workflows/unittest_ci.yml`, `unittest_ci_cpu.yml` | Pin `torch` and `fbgemm-gpu` to the release versions. Set the `cuda-tag` list to the shipped CUDA set. Match the Python matrix to torch (e.g. v1.10 dropped 3.10). |
| `.github/scripts/filter.py` | Exclude the CUDA versions FBGEMM doesn't ship (v1.10: `("cu134", "cu135")`). |
| `.github/workflows/release_build.yml` (PyPI upload, Step 15) | Pin versions **and install torch and fbgemm-gpu with `--index-url https://download.pytorch.org/whl/<cuda>`, not from PyPI.** FBGEMM's PyPI wheels can be missing Python versions (fbgemm-gpu 1.9.0 never had cp315), and one failed install cancels the whole upload run. |
| `.github/workflows/build-wheels-linux.yml` | Keep the generate-matrix on test-infra **`main`**. Do **not** pin it to test-infra `release/2.x`: that branch assigns release-only `mt-rel-*` runners, which meta-pytorch can't use (pytorch/test-infra#9485), so the run sits queued forever. |

Confirm with the user, then push both commits (Step 7 command).

## Step 10 — Run GitHub Workflows and Validate

The user needs to manually trigger the GitHub workflows at:

https://github.com/meta-pytorch/torchrec/actions

Specifically:
- **CPU unittests** — trigger and verify they pass. Use the **release channel** (or **test channel** as fallback).
- **CUDA unittests** — trigger and verify they pass. Use the **release channel** (or **test channel** as fallback).
- **Validate binaries** — ensure the release binaries are built and validated correctly. Use the **test channel**, because validate binaries checks if the `fbgemm-gpu` version matches `torchrec`, and only the test channel has the latest version since the release hasn't been promoted yet.

> **Important:** When triggering unittests, remind the user to select the **release channel** so that dependent libraries (FBGEMM, PyTorch, etc.) use their release versions rather than nightly/pre-release builds. If the release channel doesn't work (commonly due to FBGEMM not being available yet), the **test channel** can be used as a fallback. Validate binaries should always use the **test channel**.
>
> In practice FBGEMM is not on the release channel yet at cut time, so the **test channel is the normal choice** (v1.9 and v1.10 both tested on it). Run Validate binaries **after** the rc tag (Step 11), because it installs the torchrec wheels the tag uploaded to the test channel.

### Verifying the Workflow Logs

Beyond checking that the workflows succeed, the user should also inspect the **raw logs** to verify the correct dependency versions were installed. Search the logs for `fbgemm-gpu` and `torch` install lines.

**What to look for:**

1. **Release channel URL** — The `--index-url` should be a release channel, e.g.:
   - `https://download.pytorch.org/whl/cpu` (CPU)
   - `https://download.pytorch.org/whl/cu130` (CUDA)
   - There should be **no** `test` or `nightly` suffix (e.g., `whl/test/cpu` or `whl/nightly/cpu` means the wrong channel was used).

2. **Dependency versions** — The installed versions of `torch` and `fbgemm-gpu` should match this release. Example log lines for v1.5.0:
   ```
   pip install fbgemm-gpu --index-url https://download.pytorch.org/whl/cpu
   Successfully installed fbgemm-gpu-1.5.0+cpu numpy-2.3.5
   pip install torch --index-url https://download.pytorch.org/whl/cpu
   Successfully installed torch-2.10.0+cpu
   ```

### Local Wheel Validation

`Validate binaries` covers a fixed matrix. To check the published wheels directly, install them into a fresh venv on a GPU machine and import them, for each Python and CUDA variant you care about:

```bash
uv venv -p 3.13 /tmp/torchrec-venv && . /tmp/torchrec-venv/bin/activate
uv pip install torch==2.15.0 fbgemm-gpu==1.10.0 torchrec==1.10.0 \
  --index-url https://download.pytorch.org/whl/test/cu132 \
  --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match
python -c "import torch, fbgemm_gpu, torchrec; print(torch.__version__, fbgemm_gpu.__version__, torchrec.__version__, torch.cuda.is_available())"
```

Use the `test` channel before promotion (Step 14), for the same reason `Validate binaries` does. `tensordict`, a torchrec dependency, isn't on download.pytorch.org, so the PyPI extra index is needed.

**Interpreting an `undefined symbol` failure.** If importing `fbgemm_gpu` raises `OSError: ... undefined symbol: ...`, the `.so` exists but doesn't match the `torch` it resolved to (or doesn't link a library it needs). Confirm which symbol is missing before escalating:

```bash
python -c "import ctypes, torch; ctypes.CDLL('<site-packages>/fbgemm_gpu/fbgemm_gpu_py.so')"  # prints the real error
nm -D --undefined-only <site-packages>/fbgemm_gpu/<failing>.so | c++filt | grep <symbol>
```

A genuine mismatch means the published `fbgemm-gpu` wheel needs an FBGEMM-side rebuild against the final torch. It's not a torchrec-side fix, and it blocks the release. Rule out a stale environment first by re-running in a fresh venv.

## Step 11 — Create a Release Candidate Tag

Create a release candidate tag following the naming pattern `v<version>-rc<N>` (e.g., `v1.5.0-rc1` for the first candidate). Use a plain (lightweight) tag on the release-branch head, as past releases did:

```bash
git tag v<version>-rc1 <release_branch_head_sha>
```

**Pushing the tag uploads to the test channel.** The Build Linux Wheels workflow uploads only for `refs/tags/v*` pushes, so this is the step that puts `torchrec-<version>+cpu/+cuXXX` on https://download.pytorch.org/whl/test/torchrec/. Check that the files appear before running Validate binaries.

If this is a subsequent release candidate (e.g., after fixes), increment the rc number (`-rc2`, `-rc3`, etc.).

Check existing tags to determine the next rc number:

```bash
git tag | grep v<version>
```

Push it after the user approves:

```bash
git push https://github.com/meta-pytorch/torchrec.git refs/tags/v<version>-rc1
```

**Example:** `git tag v1.10.0-rc1 790eec01 && git push https://github.com/meta-pytorch/torchrec.git refs/tags/v1.10.0-rc1`

## Step 12 — Draft Release Notes

Generate release notes and review them interactively with the user.

### 12.1 — Gather Commits

Gather all commits between the previous release and the current one:

```bash
git log --oneline origin/release/<previous_version>..release/<version>
```

Also gather author information to identify feature owners:

```bash
git log --oneline --format="%h %s | %an" origin/release/<previous_version>..release/<version>
```

### 12.2 — Draft Initial Release Notes

Organize the commits into the following structure:

```markdown
## Announcement
<!-- Optional: upcoming changes, deprecations, migration notices -->

## New Features
### <Feature Name>
<Short paragraph describing the feature, its motivation, and impact.>
* <Item description> [#PR1, #PR2]
* <Item description> [#PR3]

### <Another Feature>
...

## Change Log
* <Item> [#PR]
* <Item> [#PR1, #PR2]
* [full change log](https://github.com/meta-pytorch/torchrec/compare/release/<previous_version>...release/<version>)

### compatibility
* fbgemm-gpu==<version>
* torch==<version>

### test results
<!-- Add test result screenshot after Step 9 workflows pass -->
```

**Length target: about 5–7k characters**, roughly the size of v1.5–v1.8. Release notes have grown every cycle (v1.2: 1k chars, v1.5: 5.5k, v1.9.0: 11.5k, v1.10.0: 16k with 12 feature sections and 76 bullets), and most OSS readers only need what changes when they upgrade, the headline features, and how to install. Keep it readable:

- **Announcement and compatibility:** always include breaking changes (dropped Python/CUDA versions, moved or removed APIs) and the exact `torch` / `fbgemm-gpu` versions. These are the most-read parts.
- **New Features:** at most about 6 sections. Each gets a 1–2 sentence paragraph on what it is and why it matters, plus **up to 3 bullets**. Leave PR-by-PR internals (individual kernels, refactors, tuning knobs) to the full change log.
- **Change Log:** about 10 notable items (user-visible fixes, behavior changes, deprecations). The `full change log` compare link covers everything else.
- When there's too much to fit, fold it into fewer, broader sections rather than adding more.

**Guidelines for initial draft:**
- Group related commits under descriptive subsections in **New Features**.
- Each subsection should have a short summary paragraph followed by bullet items with PR references (e.g., `[#1234]`).
- Consolidate related commits into single items where possible (e.g., multiple PRs for the same feature).
- Smaller improvements, bug fixes, and miscellaneous changes go in **Change Log**.
- Use `git log --format="%h %s | %an"` to identify the main author of each feature area.

### 12.3 — Interactive Review with User

Walk through each New Features section with the user and ask for feedback:

- **Categorization** — Should items be promoted to New Features or demoted to Change Log?
- **Consolidation** — Should related items be merged into a single line?
- **Missing commits** — Check by author (`git log --author="<name>"`) to find commits that may be missing.
- **Descriptions** — Are the descriptions accurate? The user or feature owners may provide better context.
- **Naming** — Are the section/item names appropriate?

### 12.4 — Finalize

- Confirm **compatibility** versions (`fbgemm-gpu` and `torch`) with the user.
- Add **test results** after the Step 10 workflows pass: a link and pass count for each run (CPU unittests, CUDA unittests, the rc-tag wheel build, Validate binaries), or a screenshot.
- Save the release notes to `docs/release_notes_<version>.md`.

**Example:** For v1.5.0, commits were gathered with:
```bash
git log --oneline origin/release/v1.4.0..release/V1.5.0
```

## Step 13 — Announce the Release

Draft any release announcement with the user and review it before posting. (The Meta-internal announcement is covered in `release-cut-internal`.) Typical content: a link to the GitHub release, supported Python and CUDA versions, how to install, the Announcement items, a short summary of the New Features, and thanks to the people who helped.

For install instructions, only point at PyPI once Step 17 confirms a PyPI install works. Otherwise give a download.pytorch.org command, keeping PyPI as an extra index, because torchrec dependencies such as `tensordict` are only on PyPI:

```bash
pip install torch torchrec fbgemm-gpu --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple
```

pip prefers the `+cu132` builds, since local versions sort higher.

## Step 14 — Promote the TorchRec Build

Ask the PyTorch infra team to promote the TorchRec build from the test channel to the stable/release channel.

1. Clone or navigate to the [pytorch/test-infra](https://github.com/pytorch/test-infra) repository.
2. Update `TORCHREC_VERSION` in two files:
   - `release/promote.sh` — update `TORCHREC_VERSION` to the new version (e.g., `1.4.0` → `1.5.0`)
   - `release/release_versions.sh` — update `TORCHREC_VERSION` to the new version (e.g., `1.4.0` → `1.5.0`)
3. Create a PR from the user's fork (the release owner has read-only access to pytorch/test-infra) with:
   - **Title:** `[test-infra] update TorchRec release version to v<version>`
   - **Summary:** Include a link to the release tag, a screenshot or links of passing CI workflows from Step 10, and verification of `torchrec.__version__` output.
   - **FBGEMM ordering:** ask dev-infra to promote TorchRec **together with or after** fbgemm-gpu. FBGEMM opens its own `FBGEMM_GPU_VERSION` PR (v1.9: #8939, v1.10: #9607); link it.
4. Ask the PyTorch dev-infra (release) team to review and merge.

**Example PRs:** https://github.com/pytorch/test-infra/pull/7557, https://github.com/pytorch/test-infra/pull/9640 (v1.10.0)

**What happens after the merge.** Merging moves no packages. Dev-infra then runs [release-download-pytorch-org.yml](https://github.com/pytorch/test-infra/blob/main/.github/workflows/release-download-pytorch-org.yml) with `package=torchrec`: first a dry run, whose summary lists the wheels it would copy (one `py3-none-any` wheel per CUDA target), then `dryrun=disabled`. That copies the wheels from `whl/test` to `whl/` (stable). It does **not** upload to PyPI (Step 15).

> **Why the ordering matters:** torchrec depends on `fbgemm-gpu` without a version pin. In v1.10, TorchRec reached stable about 4 hours before FBGEMM. During that window, stable `cu132` had no fbgemm-gpu at all, and `cpu` paired torch 2.15 with fbgemm-gpu 1.9.0, which fails to load (`OSError: Could not load this library: .../fbgemm_gpu_py.so`).

## Step 15 — Upload to PyPI

The PyPI upload is **not** done by dev-infra and is not automatic. Run TorchRec's own **Push Binary Release** workflow (`.github/workflows/release_build.yml`) on the release branch, after the user approves:

```bash
gh workflow run release_build.yml -R meta-pytorch/torchrec --ref release/<version>
```

It builds `torchrec-<version>-pyNN-none-any.whl` for each Python with `OFFICIAL_RELEASE=1`. Each wheel is installed with torch and fbgemm-gpu and import-tested on a GPU runner, then uploaded with `twine` using the `PYPI_TOKEN` repo secret. `--skip-existing` makes re-runs safe if one Python fails.

Before running:

- `release_build.yml` must install torch and fbgemm-gpu from download.pytorch.org (Step 9.2). Otherwise missing FBGEMM PyPI wheels fail the run.
- The release owner should be an **Owner** of the PyPI project (https://pypi.org/manage/project/torchrec/collaboration/; an existing Owner has to invite them).
- Uploading TorchRec does not need to wait for FBGEMM's PyPI upload. Without FBGEMM's wheels, a PyPI install is broken either way, since the previous torchrec pairs the new torch with an old fbgemm-gpu. Uploading TorchRec fixes the Python versions FBGEMM already covers.

## Step 16 — Publish the GitHub Release

Once the stable channel installs cleanly (Step 17), publish the release notes as a GitHub release attached to the rc tag, titled `v<version>`, marked Latest (past releases: `v1.9.2` on `v1.9.2-rc3`, `v1.10.0` on `v1.10.0-rc1`):

```bash
gh release create v<version>-rc<N> -R meta-pytorch/torchrec --title v<version> --latest \
  --notes-file <release_notes_without_draft_comments>.md
```

Strip draft-only HTML comments and TODO markers from the notes first.

## Step 17 — Verify Installs, Then Post

After promotion and the PyPI upload, install into fresh venvs on a GPU machine and run a small smoke test (import `torch`, `fbgemm_gpu`, `torchrec`, and run a `KeyedJaggedTensor` permute on CUDA):

- **Stable:** each shipped variant, e.g. `pip install torch torchrec==<version> fbgemm-gpu --index-url https://download.pytorch.org/whl/cu132 --extra-index-url https://pypi.org/simple`.
- **PyPI:** `pip install torch torchrec==<version>` for each supported Python.

**Pin `torchrec==<version>`** and check that `torchrec.__version__` matches. Unpinned, pip silently falls back to an older torchrec when a wheel is missing for some Python, and the smoke test passes on the wrong version. In v1.10, Python 3.15 resolved to torchrec 0.1.0, because PyPI had no fbgemm-gpu wheel for 3.15. A pinned install fails loudly instead.

FBGEMM's PyPI wheels are a separate build from its download.pytorch.org wheels. In v1.10, fbgemm-gpu 1.10.0 on PyPI had only cp311/cp312, and those failed to load with PyPI torch 2.15.0 (`undefined symbol: cublasGemmStridedBatchedEx`), while the download.pytorch.org wheels worked. Report problems like this to the FBGEMM team. A broken FBGEMM wheel is not a TorchRec fix.

Then publish the announcement from Step 13.
