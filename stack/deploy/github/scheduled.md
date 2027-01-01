# Run a Rattle program on a schedule

[`scheduled.yml`](scheduled.yml) proves your program and runs it at the times you set.

1. Copy `scheduled.yml` to `.github/workflows/scheduled.yml` in your repository.
2. Set `PROGRAM`, and the times in `cron` (UTC, [five fields](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule)).
3. Merge it into the default branch: GitHub runs a schedule only from there.

| Know this | |
|---|---|
| Times are not exact | A run often starts minutes late, and GitHub may drop one when it is very busy |
| Public repositories | GitHub turns the schedule off after 60 days with no activity |
| Private repositories | Each run uses your plan's minutes, about one for each run of a small program |
| A failed run | The one who last changed the `cron` line gets the e-mail |

To run it now: Actions, Scheduled job, Run workflow. A program that needs a key gets it as [secrets.md](secrets.md) shows.

## What has run

On 2026-12-25, in a private repository: the same file ran when started by hand. It proved the program and ran it. A `cron` of every five minutes started no run in 50 minutes.

On 2026-12-29, in a [public repository](https://github.com/BackendCat/rattle-actions-check), with a `cron` of every 15 minutes: [GitHub started it by the schedule](https://github.com/BackendCat/rattle-actions-check/actions/runs/52625556951). The run proved the program and ran it. The first start came about six hours after the workflow reached the default branch.
