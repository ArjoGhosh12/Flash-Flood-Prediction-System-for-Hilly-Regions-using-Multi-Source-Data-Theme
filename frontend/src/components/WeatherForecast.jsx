import { useState } from "react";

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from "recharts";

import { CloudRain } from "lucide-react";

export default function WeatherForecast({ weather }) {

  const [location, setLocation] = useState("");

  const forecasts = weather?.forecasts || [];

  const selected =
    forecasts.find((item) => item.location === location)
    || forecasts[0];

  if (!selected) {
    return (
      <div className="panel">
        Weather forecast unavailable.
      </div>
    );
  }

  const daily = selected.daily;

  const chartData = daily.time.map((date, index) => ({
    date: date.slice(5),
    rainfall: daily.rain_sum[index],
    precipitation: daily.precipitation_sum[index],
    probability: daily.precipitation_probability_max[index],
    maxTemp: daily.temperature_2m_max[index],
    minTemp: daily.temperature_2m_min[index],
  }));

  return (
    <div className="panel">

      <div className="flex flex-wrap justify-between
        items-center gap-4 mb-5">

        <div className="flex items-center gap-3">

          <CloudRain className="text-cyan-400" />

          <div>
            <h2 className="text-lg font-semibold">
              Seven-Day Weather Forecast
            </h2>

            <p className="text-sm text-slate-400">
              Open-Meteo · {weather.data_freshness}
            </p>
          </div>

        </div>

        <select
          value={selected.location}
          onChange={(e) => setLocation(e.target.value)}
          className="bg-slate-900 border border-slate-700
            rounded-lg px-4 py-2"
        >
          {forecasts.map((item) => (
            <option key={item.location}>
              {item.location}
            </option>
          ))}
        </select>

      </div>

      <p className="text-xs text-slate-400 mb-4">
        Retrieved: {weather.generated_at_utc}
      </p>

      <div className="h-72">

        <ResponsiveContainer width="100%" height="100%">

          <BarChart data={chartData}>

            <CartesianGrid
              stroke="#263244"
              strokeDasharray="3 3"
            />

            <XAxis dataKey="date" stroke="#94a3b8" />

            <YAxis stroke="#94a3b8" unit=" mm" />

            <Tooltip
              contentStyle={{
                background: "#111827",
                border: "1px solid #334155",
              }}
            />

            <Bar
              dataKey="precipitation"
              name="Precipitation (mm)"
              fill="#38bdf8"
              radius={[5, 5, 0, 0]}
            />

          </BarChart>

        </ResponsiveContainer>

      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4
        xl:grid-cols-7 gap-3 mt-5">

        {chartData.map((day) => (

          <div
            key={day.date}
            className="bg-slate-900 border border-slate-800
              rounded-xl p-3 text-center"
          >

            <p className="text-sm text-slate-400">
              {day.date}
            </p>

            <CloudRain
              className="mx-auto my-3 text-blue-400"
            />

            <p className="font-bold">
              {day.precipitation ?? "—"} mm
            </p>

            <p className="text-xs text-cyan-400 mt-2">
              {day.probability ?? "—"}% chance
            </p>

            <p className="text-xs text-slate-400 mt-2">
              {day.minTemp ?? "—"}° / {day.maxTemp ?? "—"}°
            </p>

          </div>

        ))}

      </div>

      <p className="text-xs text-slate-500 mt-4">
        Supplementary weather forecast.
        Not an input to the trained flood models.
      </p>

    </div>
  );
}