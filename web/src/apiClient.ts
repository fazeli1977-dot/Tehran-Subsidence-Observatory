import type {
  ClimateResponse,
  GeoJsonCollection,
  LayerKey,
  OsmExposureResponse,
  OverviewResponse,
  PointQueryResult,
  PointSeriesItem,
  RasterLayerMeta,
} from "./types";

declare const __TSO_STATIC_DEMO__: boolean;
export const IS_STATIC_DEMO = typeof __TSO_STATIC_DEMO__ !== "undefined" && __TSO_STATIC_DEMO__;

interface GridMeta {
  rows: number;
  cols: number;
  origin_lon: number;
  origin_lat: number;
  px_lon: number;
  px_lat: number;
  metrics_step: number;
  metrics_shape: [number, number];
  metrics_bands: [string, number][];
  series_step: number;
  series_shape: [number, number];
  desc_dates: string[];
  asc_dates: string[];
}

const _jsonCache = new Map<string, Promise<any>>();
const _binCache = new Map<string, Promise<Int16Array>>();

function fetchJsonCached<T>(url: string): Promise<T> {
  if (!_jsonCache.has(url)) {
    _jsonCache.set(url, fetch(url).then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}: ${url}`);
      return r.json();
    }));
  }
  return _jsonCache.get(url)!;
}

function fetchInt16Binz(url: string): Promise<Int16Array> {
  if (!_binCache.has(url)) {
    _binCache.set(url, (async () => {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${url}`);
      const buf = await res.arrayBuffer();
      const u8 = new Uint8Array(buf);
      if (u8.length >= 2 && u8[0] === 0x1f && u8[1] === 0x8b && (globalThis as any).DecompressionStream) {
        const ds = new (globalThis as any).DecompressionStream("gzip");
        const dec = await new Response(new Blob([buf]).stream().pipeThrough(ds)).arrayBuffer();
        return new Int16Array(dec);
      }
      return new Int16Array(buf);
    })());
  }
  return _binCache.get(url)!;
}

function pointInRing(lon: number, lat: number, ring: number[][]): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const xi = ring[i][0], yi = ring[i][1];
    const xj = ring[j][0], yj = ring[j][1];
    const intersect = (yi > lat) !== (yj > lat) && lon < ((xj - xi) * (lat - yi)) / (yj - yi + 1e-18) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function pointInPolyCoords(lon: number, lat: number, poly: number[][][]): boolean {
  if (!poly.length || !pointInRing(lon, lat, poly[0])) return false;
  for (let i = 1; i < poly.length; i++) if (pointInRing(lon, lat, poly[i])) return false;
  return true;
}

function findCounty(lon: number, lat: number, fc: GeoJsonCollection): PointQueryResult["county"] {
  for (const feat of fc.features) {
    const g = feat.geometry;
    const hit = g.type === "Polygon"
      ? pointInPolyCoords(lon, lat, g.coordinates)
      : g.type === "MultiPolygon" && (g.coordinates as number[][][][]).some((p) => pointInPolyCoords(lon, lat, p));
    if (hit) {
      return {
        adm2_pcode: String(feat.properties?.adm2_pcode ?? ""),
        name_en: String(feat.properties?.adm2_name ?? feat.properties?.stats?.name_en ?? ""),
        name_fa: String(feat.properties?.adm2_name1 ?? feat.properties?.stats?.name_fa ?? ""),
      };
    }
  }
  return null;
}

export const getOverlayUrl = (layer: LayerKey): string =>
  IS_STATIC_DEMO ? `/demo/overlays/${layer}.png` : `/api/raster/${layer}/overlay.png`;

export const getRasterExportUrl = (layer: LayerKey): string =>
  IS_STATIC_DEMO ? `/demo/exports/${layer}.tif` : `/api/export/raster/${layer}.tif`;

export const getCountyCsvUrl = (): string =>
  IS_STATIC_DEMO ? "/demo/exports/county_stats.csv" : "/api/export/county-stats.csv";

export function getPointCsvHref(pt: PointQueryResult): string {
  if (!IS_STATIC_DEMO) return `/api/export/point-timeseries.csv?lat=${pt.lat}&lon=${pt.lon}`;
  const lines = [
    "# Tehran Subsidence Observatory | Sentinel-1A/1D SBAS LOS Displacement Time Series",
    `# Coordinate: lat=${pt.lat}, lon=${pt.lon} | Vertical mm/yr=${pt.metrics.vertical_mm_yr ?? ""}`,
    "geometry,date_utc,cumulative_los_displacement_mm,burst_ids",
    ...pt.descending_series.map((s) => `DESCENDING,${s.date},${s.displacement_mm},"${s.burst_ids.join(";")}"`),
    ...pt.ascending_series.map((s) => `ASCENDING,${s.date},${s.displacement_mm},"${s.burst_ids.join(";")}"`),
  ];
  return "data:text/csv;charset=utf-8," + encodeURIComponent(lines.join("\n"));
}

export const fetchOverview = (): Promise<OverviewResponse> =>
  fetchJsonCached(IS_STATIC_DEMO ? "/demo/overview.json" : "/api/overview");

export const fetchLayers = (): Promise<{ layers: RasterLayerMeta[] }> =>
  fetchJsonCached(IS_STATIC_DEMO ? "/demo/layers.json" : "/api/raster/layers");

export const fetchCounties = (): Promise<GeoJsonCollection> =>
  fetchJsonCached(IS_STATIC_DEMO ? "/demo/counties.json" : "/api/boundaries/counties");

export const fetchClimate = (): Promise<ClimateResponse> =>
  fetchJsonCached(IS_STATIC_DEMO ? "/demo/climate.json" : "/api/climate/tehran");

export async function fetchOsmExposure(category: string): Promise<OsmExposureResponse> {
  if (!IS_STATIC_DEMO) {
    return fetchJsonCached(`/api/exposure/osm?category=${encodeURIComponent(category)}`);
  }
  const [base, topMap] = await Promise.all([
    fetchJsonCached<OsmExposureResponse>("/demo/osm.json"),
    fetchJsonCached<Record<string, OsmExposureResponse["top_exposed_features"]>>("/demo/osm_top_by_cat.json"),
  ]);
  const features = category === "all" || !category
    ? base.geojson.features
    : base.geojson.features.filter((f) => f.properties?.category === category);
  return {
    ...base,
    top_exposed_features: topMap[category] ?? base.top_exposed_features,
    geojson: { type: "FeatureCollection", features },
  };
}

export async function queryPoint(lat: number, lon: number): Promise<PointQueryResult> {
  if (!IS_STATIC_DEMO) {
    const r = await fetch(`/api/query/point?lat=${lat.toFixed(6)}&lon=${lon.toFixed(6)}`);
    return r.json();
  }
  const presets = await fetchJsonCached<PointQueryResult[]>("/demo/point_presets.json");
  const exact = presets.find((p) => Math.hypot(p.lat - lat, p.lon - lon) < 0.0008);
  if (exact) return exact;

  const [meta, mArr, sArr, counties] = await Promise.all([
    fetchJsonCached<GridMeta>("/demo/point_grid_meta.json"),
    fetchInt16Binz("/demo/point_metrics.binz"),
    fetchInt16Binz("/demo/point_series.binz"),
    fetchCounties(),
  ]);
  const row = Math.floor((lat - meta.origin_lat) / meta.px_lat);
  const col = Math.floor((lon - meta.origin_lon) / meta.px_lon);
  const inside = row >= 0 && row < meta.rows && col >= 0 && col < meta.cols;
  const county = findCounty(lon, lat, counties);

  const vals: Record<string, number | null> = {};
  const [mh, mw] = meta.metrics_shape;
  const mr = Math.min(mh - 1, Math.max(0, Math.floor(row / meta.metrics_step)));
  const mc = Math.min(mw - 1, Math.max(0, Math.floor(col / meta.metrics_step)));
  meta.metrics_bands.forEach(([key, sc], bIdx) => {
    if (!inside) { vals[key] = null; return; }
    const raw = mArr[bIdx * mh * mw + mr * mw + mc];
    vals[key] = raw === -32768 ? null : Number((raw / sc).toFixed(2));
  });

  const desc_series: PointSeriesItem[] = [];
  const asc_series: PointSeriesItem[] = [];
  if (inside) {
    const [sh, sw] = meta.series_shape;
    const sr = Math.min(sh - 1, Math.max(0, Math.floor(row / meta.series_step)));
    const sc = Math.min(sw - 1, Math.max(0, Math.floor(col / meta.series_step)));
    const off = sr * sw + sc;
    const stride = sh * sw;
    meta.desc_dates.forEach((d, i) => {
      const raw = sArr[i * stride + off];
      if (raw !== -32768) desc_series.push({ date: d, displacement_mm: Number((raw / 10).toFixed(2)), burst_ids: ["D35/D137 SBAS"] });
    });
    meta.asc_dates.forEach((d, i) => {
      const raw = sArr[(meta.desc_dates.length + i) * stride + off];
      if (raw !== -32768) asc_series.push({ date: d, displacement_mm: Number((raw / 10).toFixed(2)), burst_ids: ["A28 SBAS"] });
    });
  }

  const coverage_status: PointQueryResult["coverage_status"] =
    vals.vertical_mm_yr !== null ? "dual_geometry"
      : vals.desc_los_mm_yr !== null || vals.asc_los_mm_yr !== null ? "single_geometry_only"
      : "no_sar_coverage";

  return {
    lat: Number(lat.toFixed(6)),
    lon: Number(lon.toFixed(6)),
    grid_rc: inside ? [row, col] : null,
    inside_province: county !== null,
    county,
    coverage_status,
    metrics: vals as unknown as PointQueryResult["metrics"],
    descending_series: desc_series,
    ascending_series: asc_series,
  };
}
