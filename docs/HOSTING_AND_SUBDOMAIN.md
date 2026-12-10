# Hosting & Subdomain Assessment

- Production runtime footprint (~47 MB): src/tso/, config/settings.yaml, web/dist/, data/processed/province/province_2026/, data/cache/{boundaries,climate,osm/tehran_infrastructure.geojson}.
- Exclude data/raw/, data/interim/, DEM tiles, and web/node_modules/ when deploying.
- Subdomain Options: (A) Linux VPS + Nginx/Caddy reverse proxy to 127.0.0.1:8000 with Let's Encrypt HTTPS; (B) Docker container on Fly.io/Railway/Render with CNAME; (C) Self-hosted Windows/Linux + Cloudflare Tunnel.

## Cloudflare Pages deployment

The live site at <https://tehran-subsidence-observatory.pages.dev/> is a static bundle produced by `npm run build:pages` inside `web/`. The Pages project uses Direct Upload, so it is published by a command rather than by a Git integration.

`.github/workflows/web.yml` runs the tests and the Pages build on every pull request and on every push to `main`, then publishes the resulting artifact to production. Publishing is skipped with a notice until two repository secrets exist:

- `CLOUDFLARE_API_TOKEN` — an API token with the **Cloudflare Pages: Edit** permission.
- `CLOUDFLARE_ACCOUNT_ID` — the account id shown in the Cloudflare dashboard.

The same workflow can be started by hand from the Actions tab (`workflow_dispatch`) when a deployment needs to be repeated without a new commit.

To publish from a workstation instead, build and upload manually:

```bash
cd web
npm ci
npm run build:pages
npx wrangler pages deploy dist-pages --project-name=tehran-subsidence-observatory --branch=main
```
