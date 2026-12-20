import { useEffect } from "react";

import {
  MapContainer,
  TileLayer,
  GeoJSON,
  LayersControl,
  useMap,
} from "react-leaflet";

import L from "leaflet";

import "leaflet/dist/leaflet.css";

const COLORS = {
  "Very Low": "#15803d",
  Low: "#84cc16",
  Moderate: "#eab308",
  High: "#f97316",
  "Very High": "#dc2626",
  Unknown: "#9ca3af",
};

function FitBounds({ data }) {
  const map = useMap();

  useEffect(() => {
    if (!data?.features?.length) return;

    const layer = L.geoJSON(data);
    const bounds = layer.getBounds();

    if (bounds.isValid()) {
      map.fitBounds(bounds, {
        padding: [15, 15],
      });
    }
  }, [data, map]);

  return null;
}

function formatScore(value) {
  return value == null
    ? "Unavailable"
    : Number(value).toFixed(4);
}

export default function HazardMap({ data, date, model }) {
  const style = (feature) => ({
    fillColor:
      COLORS[feature.properties.composite_hazard_level] ||
      COLORS.Unknown,

    weight: 0.6,

    color: "#475569",

    fillOpacity: 0.75,
  });

  const onEachFeature = (feature, layer) => {
    const p = feature.properties;

    const popup = document.createElement("div");

    const title = document.createElement("strong");

    title.textContent = p.village_name || "Unknown village";

    popup.appendChild(title);

    const details = [
      ["Date", p.date],
      ["Hazard level", p.composite_hazard_level],
      ["Static susceptibility",
        formatScore(p.static_susceptibility_index)],
      ["District ML score",
        formatScore(p.ml_hazard_score)],
      ["Composite index",
        formatScore(p.composite_hazard_index)],
      ["Model", p.model_name],
      ["Mapping status", p.mapping_status],
    ];

    details.forEach(([label, value]) => {
      const line = document.createElement("div");
      line.textContent = `${label}: ${value ?? "Unknown"}`;
      popup.appendChild(line);
    });

    layer.bindPopup(popup);

    const tooltip = document.createElement("span");

    tooltip.textContent =
      `${p.village_name || "Unknown"} — ` +
      `${p.composite_hazard_level || "Unknown"}`;

    layer.bindTooltip(tooltip, {
      sticky: true,
    });

    layer.on({
      mouseover: (event) => {
        event.target.setStyle({
          weight: 2,
          fillOpacity: 0.95,
        });
      },

      mouseout: (event) => {
        event.target.setStyle(style(feature));
      },
    });
  };

  return (
    <div className="panel">
      <div className="flex justify-between items-center mb-4">
        <div>
          <h2 className="text-lg font-semibold">
            Geographical Hazard Assessment
          </h2>

          <p className="text-sm text-slate-500">
            Chamoli district · {date}
          </p>
        </div>
      </div>

      <div className="h-[550px] relative">
        <MapContainer
          center={[30.45, 79.5]}
          zoom={9}
          scrollWheelZoom
        >
          <LayersControl position="topright">

            <LayersControl.BaseLayer checked name="Street Map">
                <TileLayer
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
                maxZoom={19}
                />
            </LayersControl.BaseLayer>

            <LayersControl.BaseLayer name="Terrain Map">
                <TileLayer
                attribution="Map data: &copy; OpenStreetMap contributors, SRTM | Map style: &copy; OpenTopoMap (CC-BY-SA)"
                url="https://{s}.tile.opentopomap.org/{z}/{x}/{y}.png"
                maxNativeZoom={17}
                maxZoom={19}
                />
            </LayersControl.BaseLayer>

            <LayersControl.BaseLayer name="Dark Background">
                <TileLayer
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
                url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
                className="dark-map-tiles"
                maxZoom={19}
                />
            </LayersControl.BaseLayer>

            </LayersControl>

          {data && (
            <>
              <GeoJSON
                key={`${date}-${model}`}
                data={data}
                style={style}
                onEachFeature={onEachFeature}
              />

              <FitBounds data={data} />
            </>
          )}
        </MapContainer>
      </div>

      <div className="flex flex-wrap gap-5 mt-5">
        {Object.entries(COLORS).map(([label, color]) => (
          <div key={label} className="flex items-center gap-2">
            <span
              className="w-3 h-3 rounded-sm"
              style={{ backgroundColor: color }}
            />

            <span className="text-xs text-slate-400">
              {label}
            </span>
          </div>
        ))}
      </div>

      <p className="text-xs text-slate-500 mt-4">
        Experimental composite hazard index.
        Not an official flood warning.
      </p>
    </div>
  );
}