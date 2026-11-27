export type Lang = "fa" | "en";

export type LayerKey =
  | "vertical"
  | "desc_los"
  | "asc_los"
  | "east_west"
  | "vertical_std"
  | "desc_tcoh";

export interface GeoJsonFeature {
  type: "Feature";
  geometry: {
    type: string;
    coordinates: any;
  };
  properties: Record<string, any>;
}

export interface GeoJsonCollection {
  type: "FeatureCollection";
  features: GeoJsonFeature[];
}

export interface LayerLegendStop {
  value: number;
  rgba: [number, number, number, number];
}

export interface RasterLayerMeta {
  key: LayerKey;
  title_en: string;
  title_fa: string;
  unit: string;
  convention_en: string;
  convention_fa: string;
  bounds: [number, number, number, number];
  shape: [number, number];
  vmin: number;
  vmax: number;
  legend: LayerLegendStop[];
}

export interface MetricSummary {
  valid_pixels: number;
  valid_coverage_pct: number;
  median?: number;
  mean?: number;
  p01?: number;
  p05?: number;
  p10?: number;
  p90?: number;
  min?: number;
  max?: number;
}

export interface CountyStatsRow {
  adm2_pcode: string;
  name_en: string;
  name_fa: string;
  area_sqkm: number;
  total_pixels: number;
  metrics: {
    desc_los_mm_yr?: MetricSummary;
    asc_los_mm_yr?: MetricSummary;
    vertical_mm_yr?: MetricSummary;
    east_west_mm_yr?: MetricSummary;
  };
}

export interface PointSeriesItem {
  date: string;
  displacement_mm: number;
  burst_ids: string[];
}

export interface PointQueryResult {
  lat: number;
  lon: number;
  grid_rc: [number, number] | null;
  inside_province: boolean;
  county: { adm2_pcode: string; name_en: string; name_fa: string } | null;
  coverage_status: "dual_geometry" | "single_geometry_only" | "no_sar_coverage";
  metrics: {
    vertical_mm_yr: number | null;
    vertical_std_mm_yr: number | null;
    east_west_mm_yr: number | null;
    east_west_std_mm_yr: number | null;
    desc_los_mm_yr: number | null;
    desc_los_std_mm_yr: number | null;
    desc_temporal_coherence: number | null;
    asc_los_mm_yr: number | null;
    asc_los_std_mm_yr: number | null;
    asc_temporal_coherence: number | null;
  };
  descending_series: PointSeriesItem[];
  ascending_series: PointSeriesItem[];
}

export interface ClimateStation {
  station_id: string;
  name_en: string;
  name_fa: string;
  lat: number;
  lon: number;
  start_date: string;
  end_date: string;
  days_count: number;
  total_precip_mm: number;
  insar_window_precip_mm: number;
  monthly: {
    month: string;
    precipitation_mm: number;
    et0_mm: number;
    water_balance_mm: number;
    temp_mean_c: number | null;
  }[];
}

export interface ClimateResponse {
  source: string;
  disclaimer_en: string;
  disclaimer_fa: string;
  stations: ClimateStation[];
}

export interface OsmSummaryRow {
  category: string;
  label_en: string;
  label_fa: string;
  total: number;
  covered: number;
  uncovered: number;
  gt_30_mm_yr: number;
  gt_50_mm_yr: number;
  gt_100_mm_yr: number;
  gt_200_mm_yr: number;
}

export interface OsmHotspot {
  osm_id: string;
  category: string;
  name_en: string;
  name_fa: string;
  rate_mm_yr: number;
  rate_source: string;
  lon: number;
  lat: number;
}

export interface OsmExposureResponse {
  source: string;
  disclaimer_en: string;
  disclaimer_fa: string;
  summary: OsmSummaryRow[];
  top_exposed_features: OsmHotspot[];
  geojson: GeoJsonCollection;
}

export interface OverviewResponse {
  title_en: string;
  title_fa: string;
  boundary_source: string;
  active_window: {
    start_date: string;
    end_date: string;
    label_en: string;
    label_fa: string;
  };
  coverage: {
    total_counties: number;
    counties_with_desc: number;
    counties_with_2d_vertical: number;
    desc_bursts_active: number;
    asc_bursts_active: number;
    desc_province_pct: number;
    asc_province_pct: number;
  };
  province_summary: {
    pixel_deg: number;
    looks: [number, number];
    wavelength_m: number;
    postprocess_note?: string;
  };
  scientific_notes: { en: string; fa: string }[];
}
