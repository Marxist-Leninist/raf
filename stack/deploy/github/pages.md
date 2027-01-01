# Publish a page to GitHub Pages

[`pages.yml`](pages.yml) proves your program, runs it, and publishes what it prints as `index.html`. A page of [`ui`](../../ui/README.md) is rendered to text in the same way.

1. In your repository: Settings, Pages, Source: "GitHub Actions".
2. Copy `pages.yml` to `.github/workflows/pages.yml` and set `PROGRAM`.
3. Push to `main`.

The page is public, also for most private repositories: publish nothing there that must stay private.

For more than one page, have the step write more files into `_site/`. The job that runs your code can only read; the job that publishes runs no code of yours.

## What has run

On 2026-12-25, in a private repository: the build job proved the program, wrote the page and uploaded it as the Pages artifact.

On 2026-12-29, in a [public repository](https://github.com/BackendCat/rattle-actions-check): [a push to `main`](https://github.com/BackendCat/rattle-actions-check/actions/runs/52561731065) also published [the page](https://backendcat.github.io/rattle-actions-check/). Read back over HTTPS, it was what the proved program prints.
