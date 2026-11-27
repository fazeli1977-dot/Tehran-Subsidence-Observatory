import { getOverlayUrl } from "../apiClient";
import React, { useEffect, useRef } from "react";
import maplibregl from "maplibre-gl";
import "maplibre-gl/dist/maplibre-gl.css";
import type { GeoJsonCollection, Lang, LayerKey, RasterLayerMeta } from "../types";

interface Props {
  activeLayer: RasterLayerMeta | undefined;
  layerKey: LayerKey;
  opacity: number;
  showCounties: boolean;
  showOsm: boolean;
  countiesGeojson: GeoJsonCollection | null;
  osmGeojson: GeoJsonCollection | null;
  selectedPoint: { lat: number; lon: number } | null;
  flyToCoord: { lat: number; lon: number; zoom?: number } | null;
  lang: Lang;
  onSelectPoint: (lat: number, lon: number) => void;
}

const DARK_RASTER_STYLE: maplibregl.StyleSpecification = {
  version: 8,
  sources: {
    basemap: {
      type: "raster",
      tiles: [
        "https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
      ],
      tileSize: 256,
      attribution: "© Esri, HERE, Garmin, OpenStreetMap | ESA Copernicus Sentinel-1",
    },
    basemap_labels: {
      type: "raster",
      tiles: [
        "https://services.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
      ],
      tileSize: 256,
    },
  },
  layers: [
    {
      id: "background",
      type: "background",
      paint: { "background-color": "#0b1220" },
    },
    {
      id: "basemap-tiles",
      type: "raster",
      source: "basemap",
      paint: { "raster-opacity": 0.95 },
    },
    {
      id: "basemap-labels",
      type: "raster",
      source: "basemap_labels",
      paint: { "raster-opacity": 0.85 },
    },
  ],
};

export const SubsidenceMap: React.FC<Props> = ({
  activeLayer,
  layerKey,
  opacity,
  showCounties,
  showOsm,
  countiesGeojson,
  osmGeojson,
  selectedPoint,
  flyToCoord,
  lang,
  onSelectPoint,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<maplibregl.Map | null>(null);
  const markerRef = useRef<maplibregl.Marker | null>(null);
  const onClickLatest = useRef(onSelectPoint);
  onClickLatest.current = onSelectPoint;

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;

    const map = new maplibregl.Map({
      container: containerRef.current,
      style: DARK_RASTER_STYLE,
      center: [51.42, 35.58],
      zoom: 8.7,
      minZoom: 7.2,
      maxZoom: 15,
    });
    map.addControl(new maplibregl.NavigationControl(), "top-left");
    map.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-left");

    map.on("load", () => {
      map.addSource("counties", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });
      map.addLayer({
        id: "counties-fill",
        type: "fill",
        source: "counties",
        paint: {
          "fill-color": ["match", ["get", "coverage_mode"], "marginal", "#1e293b", "transparent"],
          "fill-opacity": 0.16,
        },
      });
      map.addLayer({
        id: "counties-line",
        type: "line",
        source: "counties",
        paint: {
          "line-color": "#94a3b8",
          "line-width": 1.4,
          "line-dasharray": [3, 2],
        },
      });

      map.addSource("osm-infra", {
        type: "geojson",
        data: { type: "FeatureCollection", features: [] },
      });
      map.addLayer({
        id: "osm-lines",
        type: "line",
        source: "osm-infra",
        filter: ["==", ["geometry-type"], "LineString"],
        layout: { visibility: "none" },
        paint: {
          "line-color": [
            "match",
            ["get", "category"],
            "subway",
            "#38bdf8",
            "rail",
            "#facc15",
            "motorway",
            "#fb7185",
            "#c084fc",
          ],
          "line-width": 1.6,
          "line-opacity": 0.85,
        },
      });
      map.addLayer({
        id: "osm-points",
        type: "circle",
        source: "osm-infra",
        filter: ["==", ["geometry-type"], "Point"],
        layout: { visibility: "none" },
        paint: {
          "circle-radius": 4.2,
          "circle-color": [
            "match",
            ["get", "category"],
            "hospital",
            "#ef4444",
            "substation",
            "#f59e0b",
            "#22d3ee",
          ],
          "circle-stroke-color": "#0f172a",
          "circle-stroke-width": 1.2,
        },
      });
    });

    map.on("click", (ev) => {
      onClickLatest.current(ev.lngLat.lat, ev.lngLat.lng);
    });

    mapRef.current = map;
    return () => {
      map.remove();
      mapRef.current = null;
      markerRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !activeLayer) return;

    const applyRaster = () => {
      const [w, s, e, n] = activeLayer.bounds;
      const coords: [[number, number], [number, number], [number, number], [number, number]] = [
        [w, n],
        [e, n],
        [e, s],
        [w, s],
      ];
      const imgUrl = getOverlayUrl(layerKey);

      if (map.getLayer("tso-raster-layer")) map.removeLayer("tso-raster-layer");
      if (map.getSource("tso-raster")) map.removeSource("tso-raster");

      map.addSource("tso-raster", {
        type: "image",
        url: imgUrl,
        coordinates: coords,
      });

      const beforeId = map.getLayer("counties-fill") ? "counties-fill" : undefined;
      map.addLayer(
        {
          id: "tso-raster-layer",
          type: "raster",
          source: "tso-raster",
          paint: {
            "raster-opacity": opacity,
            "raster-resampling": "nearest",
          },
        },
        beforeId
      );
    };

    if (map.isStyleLoaded()) applyRaster();
    else map.once("load", applyRaster);
  }, [activeLayer, layerKey]);

  useEffect(() => {
    const map = mapRef.current;
    if (map && map.getLayer("tso-raster-layer")) {
      map.setPaintProperty("tso-raster-layer", "raster-opacity", opacity);
    }
  }, [opacity]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !countiesGeojson) return;
    const update = () => {
      const src = map.getSource("counties") as maplibregl.GeoJSONSource | undefined;
      if (src) src.setData(countiesGeojson as any);
      const vis = showCounties ? "visible" : "none";
      if (map.getLayer("counties-fill")) map.setLayoutProperty("counties-fill", "visibility", vis);
      if (map.getLayer("counties-line")) map.setLayoutProperty("counties-line", "visibility", vis);
    };
    if (map.isStyleLoaded()) update();
    else map.once("load", update);
  }, [countiesGeojson, showCounties]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map) return;
    const update = () => {
      if (osmGeojson) {
        const src = map.getSource("osm-infra") as maplibregl.GeoJSONSource | undefined;
        if (src) src.setData(osmGeojson as any);
      }
      const vis = showOsm ? "visible" : "none";
      if (map.getLayer("osm-lines")) map.setLayoutProperty("osm-lines", "visibility", vis);
      if (map.getLayer("osm-points")) map.setLayoutProperty("osm-points", "visibility", vis);
    };
    if (map.isStyleLoaded()) update();
    else map.once("load", update);
  }, [osmGeojson, showOsm]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !selectedPoint) return;
    if (!markerRef.current) {
      markerRef.current = new maplibregl.Marker({ color: "#38bdf8" })
        .setLngLat([selectedPoint.lon, selectedPoint.lat])
        .addTo(map);
    } else {
      markerRef.current.setLngLat([selectedPoint.lon, selectedPoint.lat]);
    }
  }, [selectedPoint]);

  useEffect(() => {
    const map = mapRef.current;
    if (!map || !flyToCoord) return;
    map.flyTo({ center: [flyToCoord.lon, flyToCoord.lat], zoom: flyToCoord.zoom ?? 11.4, duration: 900 });
  }, [flyToCoord]);

  return (
    <div className="map-shell">
      <div ref={containerRef} className="map-canvas" />
      <div className="map-overlay-chip">
        {lang === "fa"
          ? "مقیاس پیکسل: ۰٫۰۰۱° (~۱۰۰متر) | مناطق خاکستری/شفاف بدون پوشش راداری هستند"
          : "Grid: 0.001° (~100 m) | Transparent regions = outside SAR coverage"}
      </div>
    </div>
  );
};
