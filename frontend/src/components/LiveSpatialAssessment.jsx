import { useEffect, useState } from "react";

import {
  Map,
  LoaderCircle,
  AlertTriangle,
} from "lucide-react";

import HazardMap from "./HazardMap";
import HazardDistribution from "./HazardDistribution";
import VillageTable from "./VillageTable";

import {
  getLiveMap,
  getLiveVillages,
  getLiveSummary,
} from "../api/floodApi";


export default function LiveSpatialAssessment({
  model,
  prediction,
  refresh,
}) {

  const [data, setData] = useState(null);

  const [loading, setLoading] = useState(true);

  const [error, setError] = useState("");


  useEffect(() => {

    let cancelled = false;

    async function loadSpatialData() {

      setLoading(true);
      setError("");
      setData(null);

      try {

        const [
          geojson,
          villages,
          summary,
        ] = await Promise.all([
          getLiveMap(model),
          getLiveVillages(model),
          getLiveSummary(model),
        ]);

        if (cancelled) return;

        setData({
          geojson,
          villages,
          summary,
        });

      } catch (err) {

        if (!cancelled) {

          const detail = err.response?.data?.detail;

          setError(
            typeof detail === "string"
              ? detail
              : "Unable to load spatial assessments."
          );
        }

      } finally {

        if (!cancelled) {
          setLoading(false);
        }

      }
    }

    if (model && prediction) {
      loadSpatialData();
    }

    return () => {
      cancelled = true;
    };

  }, [
    model,
    prediction?.date,
    prediction?.generated_at_utc,
    refresh,
  ]);


  if (!prediction) {
    return null;
  }


  return (

    <div className="space-y-6">

      <div className="flex items-center gap-3">

        <Map className="text-cyan-400" />

        <div>

          <h2 className="text-xl font-semibold">
            Recent-Data Spatial Hazard Assessment
          </h2>

          <p className="text-sm text-slate-400 mt-1">
            Chamoli district · Village-level susceptibility
          </p>

        </div>

      </div>


      <div className="panel">

        <div className="flex items-start gap-3">

          <AlertTriangle
            className="text-amber-400 shrink-0"
          />

          <div>

            <p className="font-semibold">
              Experimental spatial assessment
            </p>

            <p className="text-sm text-slate-400 mt-2">
              Assessment date: {prediction.date}
            </p>

            <p className="text-sm text-slate-400">
              Observation cutoff:{" "}
              {prediction.observation_cutoff_date}
            </p>

            <p className="text-sm text-slate-400">
              Data freshness: {prediction.data_freshness}
            </p>

            <p className="text-xs text-amber-400 mt-3">
              Village susceptibility weighted by the
              district ML score. Not an independent
              village-level forecast or official warning.
            </p>

          </div>

        </div>

      </div>


      {loading && (

        <div className="panel flex items-center
          justify-center gap-3 py-10">

          <LoaderCircle
            className="animate-spin text-cyan-400"
          />

          <span>Loading geographical assessment...</span>

        </div>

      )}


      {error && (

        <div className="panel text-red-400">
          {error}
        </div>

      )}


      {data && !loading && (

        <>

          <div className="grid grid-cols-1
            xl:grid-cols-3 gap-6">

            <div className="xl:col-span-2">

              <HazardMap
                key={`${model}-${prediction.date}-${refresh}`}
                data={data.geojson}
                date={prediction.date}
                model={model}
              />

            </div>

            <HazardDistribution
              summary={data.summary}
            />

          </div>

          <VillageTable
            villages={data.villages}
          />

        </>

      )}

    </div>

  );
}