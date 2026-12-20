import { useEffect, useState } from "react";

import {
  Activity,
  MapPin,
  CloudRain,
  Droplets,
  RefreshCw,
  AlertTriangle,
  CalendarDays,
  LoaderCircle,
} from "lucide-react";
import LiveMonitoring from "./components/LiveMonitoring";
import Sidebar from "./components/Sidebar";
import StatCard from "./components/StatCard";
import HazardMap from "./components/HazardMap";
import HazardDistribution from "./components/HazardDistribution";
import EnvironmentalPanel from "./components/EnvironmentalPanel";
import VillageTable from "./components/VillageTable";
import ModelPerformance from "./components/ModelPerformance";

import {
  getHealth,
  getModels,
  getDates,
  predictFlood,
  getEnvironment,
  getHazardMap,
  getSpatialSummary,
  getVillageHazards,
  getFloodEvents,
  getModelPerformance,
} from "./api/floodApi";

const COLORS = {
  "Very Low": "#15803d",
  Low: "#84cc16",
  Moderate: "#eab308",
  High: "#f97316",
  "Very High": "#dc2626",
  Unknown: "#9ca3af",
};

function formatNumber(value, digits = 2) {
  return value == null
    ? "—"
    : Number(value).toFixed(digits);
}

export default function App() {
  const [active, setActive] = useState("overview");

  const [connected, setConnected] = useState(false);

  const [loading, setLoading] = useState(false);

  const [initializing, setInitializing] = useState(true);

  const [error, setError] = useState("");

  const [date, setDate] = useState("2023-08-13");

  const [model, setModel] = useState("logistic_regression");

  const [models, setModels] = useState([]);

  const [dateRange, setDateRange] = useState(null);

  const [events, setEvents] = useState([]);

  const [performance, setPerformance] = useState([]);

  const [assessment, setAssessment] = useState(null);


  // ======================================================
  // INITIALIZE BACKEND CONNECTION
  // ======================================================

  useEffect(() => {
    let cancelled = false;

    async function initialize() {
      try {
        const [health, availableModels, dates] =
          await Promise.all([
            getHealth(),
            getModels(),
            getDates(),
          ]);

        if (cancelled) return;

        setConnected(health.status === "healthy");

        setModels(availableModels);

        setDateRange(dates);

        if (availableModels.length > 0) {
          setModel(
            availableModels.some(
              (m) => m.id === "logistic_regression"
            )
              ? "logistic_regression"
              : availableModels[0].id
          );
        }

        const optionalResults = await Promise.allSettled([
          getFloodEvents(),
          getModelPerformance(),
        ]);

        if (cancelled) return;

        if (optionalResults[0].status === "fulfilled") {
          setEvents(optionalResults[0].value);
        }

        if (optionalResults[1].status === "fulfilled") {
          setPerformance(optionalResults[1].value);
        }
      } catch (err) {
        if (!cancelled) {
          setConnected(false);

          setError(
            "Unable to connect to FastAPI. " +
            "Ensure the backend is running on port 8000."
          );
        }
      } finally {
        if (!cancelled) {
          setInitializing(false);
        }
      }
    }

    initialize();

    return () => {
      cancelled = true;
    };
  }, []);


  // ======================================================
  // RUN FLOOD ASSESSMENT
  // ======================================================

  async function runAssessment(
    selectedDate = date,
    selectedModel = model
  ) {
    if (loading || !selectedDate || !selectedModel) return;

    setLoading(true);

    setError("");

    setAssessment(null);

    try {
      const [
        prediction,
        environment,
        geojson,
        summary,
        villages,
      ] = await Promise.all([
        predictFlood(selectedDate, selectedModel),

        getEnvironment(selectedDate),

        getHazardMap(selectedDate, selectedModel),

        getSpatialSummary(selectedDate, selectedModel),

        getVillageHazards(selectedDate, selectedModel),
      ]);

      setAssessment({
        date: selectedDate,
        model: selectedModel,
        prediction,
        environment,
        geojson,
        summary,
        villages,
      });

      setConnected(true);
    } catch (err) {
      const detail = err.response?.data?.detail;

      setError(
        typeof detail === "string"
          ? detail
          : "Assessment failed. Check the backend terminal."
      );

      if (!err.response) {
        setConnected(false);
      }
    } finally {
      setLoading(false);
    }
  }


  // ======================================================
  // HISTORICAL EVENT SELECTION
  // ======================================================

  function selectEvent(eventDate) {
    const selectedDate = eventDate.slice(0, 10);

    setDate(selectedDate);

    setActive("overview");

    runAssessment(selectedDate, model);
  }

  const prediction = assessment?.prediction;

  const environment = assessment?.environment;

  const summary = assessment?.summary;


  // ======================================================
  // DASHBOARD
  // ======================================================

  return (
    <div className="flex min-h-screen bg-[#0b1120]">

      <Sidebar
        active={active}
        setActive={setActive}
        connected={connected}
      />

      <main className="flex-1 min-w-0 p-5 lg:p-8">

        {/* HEADER */}

        <header className="mb-8">
          <h1 className="text-3xl font-bold">
            Flash Flood Intelligence Dashboard
          </h1>

          <p className="text-slate-400 mt-2">
            Chamoli, Uttarakhand · Multi-source
            environmental assessment
          </p>

          <p className="text-xs text-amber-400 mt-3">
            Research prototype — historical and recent-data assessments.
            Not an official flood warning.
          </p>
        </header>


        {/* MOBILE NAVIGATION */}

        <select
          value={active}
          onChange={(e) => setActive(e.target.value)}
          className="md:hidden w-full mb-5 bg-slate-900
            border border-slate-700 rounded-lg p-3"
        >
          <option value="overview">Overview</option>
          <option value="map">Hazard Map</option>
          <option value="environment">Environmental Data</option>
          <option value="events">Historical Events</option>
          <option value="models">Model Analytics</option>
          <option value="live">Live Monitoring</option>
        </select>


        {/* ASSESSMENT CONTROLS */}

        {active !== "live" && (
          <div className="panel mb-6">
            <div className="flex flex-wrap items-end gap-5">

              <div>
                <label className="block text-sm text-slate-400 mb-2">
                  Assessment Date
                </label>

                <input
                  type="date"
                  value={date}
                  min={dateRange?.start_date}
                  max={dateRange?.end_date}
                  disabled={loading}
                  onChange={(e) => setDate(e.target.value)}
                  className="bg-slate-900 border border-slate-700
                    rounded-lg px-4 py-3"
                />
              </div>

              <div>
                <label className="block text-sm text-slate-400 mb-2">
                  ML Model
                </label>

                <select
                  value={model}
                  disabled={loading}
                  onChange={(e) => setModel(e.target.value)}
                  className="bg-slate-900 border border-slate-700
                    rounded-lg px-4 py-3"
                >
                  {models.map((item) => (
                    <option key={item.id} value={item.id}>
                      {item.name}
                    </option>
                  ))}
                </select>
              </div>

              <button
                onClick={() => runAssessment()}
                disabled={
                  loading ||
                  initializing ||
                  !models.length ||
                  !date
                }
                className="flex items-center gap-2 bg-cyan-600
                  hover:bg-cyan-500 text-white px-6 py-3
                  rounded-lg font-semibold"
              >
                {loading ? (
                  <LoaderCircle size={18} className="animate-spin" />
                ) : (
                  <RefreshCw size={18} />
                )}

                {loading ? "Processing..." : "Run Assessment"}
              </button>
            </div>
          </div>


        )}

        {/* ERROR MESSAGE */}

        {active !== "live" && error && (
          <div className="flex gap-3 items-center bg-red-500/10
            border border-red-500/30 rounded-lg p-4 mb-6">

            <AlertTriangle className="text-red-400 shrink-0" />

            <p className="text-red-300 text-sm">
              {error}
            </p>
          </div>
        )}


        {/* LOADING */}

        {active !== "live" && (loading || initializing) && (
          <div className="flex items-center justify-center
            gap-3 py-12 text-slate-400">

            <LoaderCircle className="animate-spin" />

            Loading assessment resources...
          </div>
        )}


        {/* EMPTY STATE */}

        {!assessment &&
          !loading &&
          !initializing &&
          !["events", "models", "live"].includes(active) && (
            <div className="panel text-center py-16">
              <Activity
                size={45}
                className="mx-auto text-cyan-400 mb-5"
              />

              <h2 className="text-xl font-semibold">
                Ready for historical assessment
              </h2>

              <p className="text-slate-500 mt-3">
                Select a historical date and ML model,
                then click Run Assessment.
              </p>
            </div>
          )}


        {/* OVERVIEW PAGE */}

        {assessment && active === "overview" && (
          <div className="space-y-6">

            <div className="text-sm text-slate-400">
              Showing assessment for {assessment.date}
              {" · "}
              {prediction.model}
              {" · "}
              {prediction.prediction_period}
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2
              xl:grid-cols-4 gap-5">

              <StatCard
                title="District ML Score"
                value={formatNumber(prediction.hazard_score, 4)}
                subtitle={prediction.hazard_level}
                icon={Activity}
                color={COLORS[prediction.hazard_level]}
              />

              <StatCard
                title="Spatial Units"
                value={summary.total_spatial_units}
                subtitle={`${summary.valid_assessments} valid assessments`}
                icon={MapPin}
              />

              <StatCard
                title="Previous-day Rainfall"
                value={
                  environment.forecast_rainfall_daily_mm == null
                    ? "—"
                    : `${formatNumber(
                        environment.forecast_rainfall_daily_mm
                      )} mm`
                }
                subtitle="GPM IMERG"
                icon={CloudRain}
                color="#60a5fa"
              />

              <StatCard
                title="Surface Soil Moisture"
                value={formatNumber(
                  environment.forecast_soil_moisture_daily,
                  3
                )}
                subtitle="ERA5-Land · m³/m³"
                icon={Droplets}
                color="#34d399"
              />

            </div>

            <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
              <div className="xl:col-span-2">
                <HazardMap
                  data={assessment.geojson}
                  date={assessment.date}
                  model={assessment.model}
                />
              </div>

              <HazardDistribution summary={summary} />
            </div>

            <EnvironmentalPanel data={environment} />

            <VillageTable villages={assessment.villages} />

          </div>
        )}


        {/* MAP PAGE */}

        {assessment && active === "map" && (
          <div className="space-y-6">
            <HazardMap
              data={assessment.geojson}
              date={assessment.date}
              model={assessment.model}
            />

            <VillageTable villages={assessment.villages} />
          </div>
        )}


        {/* ENVIRONMENT PAGE */}

        {assessment && active === "environment" && (
          <EnvironmentalPanel data={environment} />
        )}


        {/* HISTORICAL EVENTS PAGE */}

        {active === "events" && (
          <div className="panel">
            <h2 className="text-xl font-semibold mb-6">
              Historical Flood Events
            </h2>

            <div className="space-y-4">
              {events.map((event) => (
                <div
                  key={event.episode_id}
                  className="flex flex-wrap justify-between
                    items-center gap-4 bg-slate-900
                    border border-slate-800 p-5 rounded-lg"
                >
                  <div className="flex items-center gap-4">
                    <CalendarDays className="text-cyan-400" />

                    <div>
                      <p className="font-semibold">
                        {event.date.slice(0, 10)}
                      </p>

                      <p className="text-sm text-slate-500">
                        {event.episode_id}
                      </p>
                    </div>
                  </div>

                  <button
                    disabled={loading}
                    onClick={() => selectEvent(event.date)}
                    className="bg-cyan-500/10 text-cyan-400
                      px-4 py-2 rounded-lg"
                  >
                    Analyze Event
                  </button>
                </div>
              ))}

              {!events.length && (
                <p className="text-slate-500">
                  Historical event records unavailable.
                </p>
              )}
            </div>
          </div>
        )}


        {/* MODEL ANALYTICS PAGE */}

        {active === "models" && (
          <ModelPerformance data={performance} />
        )}


        {/* LIVE MONITORING PAGE */}

        {active === "live" && <LiveMonitoring />}

        {/* FOOTER */}

        <footer className="mt-10 border-t border-slate-800
          pt-5 text-xs text-slate-500">

          FloodWatch · Experimental flash flood assessment
          using multi-source environmental data.

        </footer>

      </main>
    </div>
  );
}
