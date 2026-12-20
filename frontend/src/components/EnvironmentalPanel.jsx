import { CloudRain, Droplets, Activity } from "lucide-react";

export default function EnvironmentalPanel({ data }) {
  const indicators = [
    {
      name: "Previous-day rainfall",
      value: data?.forecast_rainfall_daily_mm,
      unit: "mm",
      icon: CloudRain,
    },
    {
      name: "Spatial maximum rainfall",
      value: data?.forecast_rainfall_spatial_max_mm,
      unit: "mm",
      icon: CloudRain,
    },
    {
      name: "3-day cumulative rainfall",
      value: data?.forecast_rainfall_sum_3d,
      unit: "mm",
      icon: CloudRain,
    },
    {
      name: "7-day cumulative rainfall",
      value: data?.forecast_rainfall_sum_7d,
      unit: "mm",
      icon: CloudRain,
    },
    {
      name: "Surface soil moisture",
      value: data?.forecast_soil_moisture_daily,
      unit: "m³/m³",
      icon: Droplets,
    },
    {
      name: "7-day mean soil moisture",
      value: data?.forecast_soil_moisture_mean_7d,
      unit: "m³/m³",
      icon: Droplets,
    },
    {
      name: "Antecedent precipitation index",
      value: data?.forecast_antecedent_precipitation_index,
      unit: "mm",
      icon: Activity,
    },
  ];

  return (
    <div className="panel">
      <h2 className="text-lg font-semibold mb-2">
        Environmental Conditions
      </h2>

      <p className="text-xs text-slate-500 mb-5">
        Observation cutoff:{" "}
        {data?.observation_cutoff_date?.slice(0, 10) || "—"}
      </p>

      <div className="space-y-5">
        {indicators.map(({ name, value, unit, icon: Icon }) => (
          <div
            key={name}
            className="flex items-center justify-between
              border-b border-slate-800 pb-3 gap-4"
          >
            <div className="flex items-center gap-3">
              <Icon size={18} className="text-cyan-400" />

              <span className="text-sm text-slate-400">
                {name}
              </span>
            </div>

            <span className="font-semibold whitespace-nowrap">
              {value == null
                ? "Unavailable"
                : `${Number(value).toFixed(
                    unit === "m³/m³" ? 3 : 2
                  )} ${unit}`}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}