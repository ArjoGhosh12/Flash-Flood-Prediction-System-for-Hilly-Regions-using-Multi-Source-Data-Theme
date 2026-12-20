import { useEffect, useState } from "react";
import LiveSpatialAssessment from "./LiveSpatialAssessment";
import {
  Activity,
  CloudRain,
  Droplets,
  Waves,
  RefreshCw,
  Clock,
  AlertTriangle,
  Bell,
} from "lucide-react";

import WeatherForecast from "./WeatherForecast";

import {
  getLivePredictions,
  getLiveEnvironment,
  getLiveWeather,
  getLiveDataQuality,
  getLiveAlerts,
  getPipelineStatus,
} from "../api/floodApi";


const format = (value, digits = 3) =>
  value == null ? "—" : Number(value).toFixed(digits);


function MetricCard({ title, value, subtitle, icon: Icon }) {

  return (
    <div className="panel">

      <div className="flex justify-between items-center">

        <p className="text-sm text-slate-400">
          {title}
        </p>

        <Icon size={21} className="text-cyan-400" />

      </div>

      <h2 className="text-3xl font-bold mt-4">
        {value}
      </h2>

      <p className="text-xs text-slate-500 mt-2">
        {subtitle}
      </p>

    </div>
  );
}


export default function LiveMonitoring() {

  const [model, setModel] = useState("logistic_regression");

  const [predictions, setPredictions] = useState([]);
  const [environment, setEnvironment] = useState(null);
  const [weather, setWeather] = useState(null);
  const [quality, setQuality] = useState(null);
  const [alerts, setAlerts] = useState(null);
  const [pipeline, setPipeline] = useState(null);

  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);


  useEffect(() => {

    const timer = setInterval(() => {
      setRefresh((value) => value + 1);
    }, 300000);

    return () => clearInterval(timer);

  }, []);


  useEffect(() => {

    let cancelled = false;

    async function loadData() {

      setLoading(true);
      setError("");
      setEnvironment(null);
      setPredictions([]);
      setWeather(null);
      setQuality(null);
      setAlerts(null);
      setPipeline(null);

      try {

        const results = await Promise.allSettled([
          getLivePredictions(),
          getLiveEnvironment(model),
          getLiveWeather(),
          getLiveDataQuality(),
          getLiveAlerts(),
          getPipelineStatus(),
        ]);

        if (cancelled) return;

        const value = (index) =>
          results[index].status === "fulfilled"
            ? results[index].value
            : null;

        const available = value(0) || [];

        setPredictions(available);
        setEnvironment(value(1));
        setWeather(value(2));
        setQuality(value(3));
        setAlerts(value(4));
        setPipeline(value(5));

        if (
          available.length &&
          !available.some((item) => item.model_id === model)
        ) {
          setModel(available[0].model_id);
        }

        if (!available.length) {
          setError("Recent ML assessments unavailable.");
        }

      } catch (err) {

        if (!cancelled) {
          setError(err.message);
        }

      } finally {

        if (!cancelled) setLoading(false);

      }
    }

    loadData();

    return () => {
      cancelled = true;
    };

  }, [model, refresh]);


  const prediction = predictions.find(
    (item) => item.model_id === model
  );

  const stale = prediction?.data_freshness === "Stale";


  return (

    <div className="space-y-6">

      {/* HEADER */}

      <div className="flex flex-wrap items-center
        justify-between gap-4">

        <div>

          <h1 className="text-2xl font-bold">
            Live Environmental Monitoring
          </h1>

          <p className="text-sm text-slate-400 mt-2">
            Chamoli District · FloodWatch
          </p>

        </div>

        <div className="flex gap-3">

          <select
            value={model}
            onChange={(e) => setModel(e.target.value)}
            className="bg-slate-900 border border-slate-700
              rounded-lg px-4 py-2"
          >

            {predictions.map((item) => (

              <option
                key={item.model_id}
                value={item.model_id}
              >
                {item.model_name}
              </option>

            ))}

          </select>

          <button
            disabled={loading}
            onClick={() => setRefresh((v) => v + 1)}
            className="bg-cyan-600 rounded-lg
              px-4 py-2 flex items-center gap-2"
          >

            <RefreshCw
              size={17}
              className={loading ? "animate-spin" : ""}
            />

            Refresh

          </button>

        </div>

      </div>

      {error && (
        <div className="panel text-red-400">
          {error}
        </div>
      )}

      {loading && (
        <p className="text-slate-400">
          Loading latest assessments...
        </p>
      )}


      {/* OBSERVATION STATUS */}

      {prediction && (

        <div className="panel flex gap-4 items-start">

          {stale
            ? <AlertTriangle className="text-amber-400" />
            : <Clock className="text-cyan-400" />
          }

          <div>

            <p className="font-semibold">
              {stale
                ? "Delayed environmental observations"
                : "Recent environmental observations"}
            </p>

            <p className="text-sm text-slate-400 mt-2">
              Observation cutoff:{" "}
              {prediction.observation_cutoff_date}
            </p>

            <p className="text-sm text-slate-400">
              Assessment date: {prediction.date}
            </p>

            <p className="text-sm text-slate-400">
              Observation age:{" "}
              {prediction.observation_age_days} days
            </p>

            <p className="text-xs text-amber-400 mt-3">
              Experimental research assessment.
              Not an official current flood warning.
            </p>

          </div>

        </div>

      )}


      {/* ENVIRONMENTAL METRICS */}

      <div className="grid grid-cols-1 sm:grid-cols-2
        xl:grid-cols-4 gap-5">

        <MetricCard
          title="District ML Score"
          value={format(prediction?.hazard_score, 4)}
          subtitle={prediction?.hazard_level || "Unavailable"}
          icon={Activity}
        />

        <MetricCard
          title="Previous-day Rainfall"
          value={
            format(environment?.forecast_rainfall_daily_mm, 2)
            + " mm"
          }
          subtitle="GPM IMERG"
          icon={CloudRain}
        />

        <MetricCard
          title="Soil Moisture"
          value={
            format(environment?.forecast_soil_moisture_daily)
            + " m³/m³"
          }
          subtitle="ERA5-Land"
          icon={Droplets}
        />

        <MetricCard
          title="Antecedent Precipitation Index"
          value={format(
            environment?.forecast_antecedent_precipitation_index
          )}
          subtitle="Historical rainfall accumulation"
          icon={Waves}
        />

      </div>


      {/* WEATHER FORECAST */}

      <WeatherForecast weather={weather} />
      {prediction && (
    <LiveSpatialAssessment
      model={model}
      prediction={prediction}
      refresh={refresh}
    />
     )}


      {/* MODEL COMPARISON */}

      <div className="panel">

        <h2 className="text-lg font-semibold mb-5">
          ML Model Comparison
        </h2>

        {predictions.map((item) => (

          <div key={item.model_id} className="mb-5">

            <div className="flex justify-between mb-2">

              <span>{item.model_name}</span>

              <span className="text-cyan-400">
                {format(item.hazard_score, 4)}
              </span>

            </div>

            <div className="h-3 bg-slate-800 rounded-full">

              <div
                className="h-full bg-cyan-500 rounded-full"
                style={{
                  width: `${item.hazard_score * 100}%`,
                }}
              />

            </div>

            <p className="text-xs text-slate-500 mt-2">
              {item.hazard_level} · {item.data_freshness}
            </p>

          </div>

        ))}

        <p className="text-xs text-slate-500">
          Experimental classification scores,
          not calibrated flood probabilities.
        </p>

      </div>


      {/* DATA QUALITY */}

      {quality && (

        <div className="panel">

          <h2 className="text-lg font-semibold mb-5">
            Environmental Data Quality
          </h2>

          <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">

            {[
              ["Total days", quality.total_days],
              ["Rainfall days", quality.valid_rainfall_days],
              ["Soil moisture days", quality.valid_soil_moisture_days],
              ["Complete days", quality.complete_days],
            ].map(([name, value]) => (

              <div key={name}>

                <p className="text-sm text-slate-400">
                  {name}
                </p>

                <p className="text-2xl font-bold mt-2">
                  {value}
                </p>

              </div>

            ))}

          </div>

        </div>

      )}


      {/* ALERTS */}

      <div className="panel">

        <div className="flex items-center gap-3 mb-5">

          <Bell className="text-amber-400" />

          <h2 className="text-lg font-semibold">
            Experimental Notifications
          </h2>

        </div>

        {alerts?.notifications?.length ? (

          alerts.notifications.map((alert, index) => (

            <div
              key={index}
              className="border border-slate-700
                rounded-lg p-4 mb-3"
            >

              <p className="font-semibold">
                {alert.title}
              </p>

              <p className="text-sm text-slate-400 mt-2">
                {alert.message}
              </p>

            </div>

          ))

        ) : (

          <p className="text-sm text-slate-400">
            Notifications unavailable.
            This does not establish flood safety.
          </p>

        )}

      </div>


      {/* PIPELINE STATUS */}

      <div className="panel">

        <h2 className="text-lg font-semibold mb-4">
          Automated Pipeline Status
        </h2>

        <p className="text-sm text-slate-400">
          Status: {pipeline?.status || "Unavailable"}
        </p>

        <p className="text-sm text-slate-400 mt-2">
          Last execution:{" "}
          {pipeline?.finished_at_utc || "Unavailable"}
        </p>

        <p className="text-sm text-slate-400 mt-2">
          Completed steps:{" "}
          {pipeline?.completed_steps?.length ?? "—"}
        </p>

      </div>

    </div>
  );
}