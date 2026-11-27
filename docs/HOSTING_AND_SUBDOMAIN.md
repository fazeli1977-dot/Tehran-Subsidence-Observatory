# Hosting & Subdomain Assessment

- Production runtime footprint (~47 MB): src/tso/, config/settings.yaml, web/dist/, data/processed/province/province_2026/, data/cache/{boundaries,climate,osm/tehran_infrastructure.geojson}.
- Exclude data/raw/, data/interim/, DEM tiles, and web/node_modules/ when deploying.
- Subdomain Options: (A) Linux VPS + Nginx/Caddy reverse proxy to 127.0.0.1:8000 with Let's Encrypt HTTPS; (B) Docker container on Fly.io/Railway/Render with CNAME; (C) Self-hosted Windows/Linux + Cloudflare Tunnel.
