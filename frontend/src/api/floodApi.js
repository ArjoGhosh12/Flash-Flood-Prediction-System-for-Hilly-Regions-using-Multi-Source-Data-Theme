import axios from "axios";

// ==========================================================
// API CONFIGURATION
// ==========================================================

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "",

  timeout: 60000,

  headers: {
    "Content-Type": "application/json",
  },
});

// ==========================================================
// SYSTEM HEALTH
// ==========================================================

export const getHealth = async () => {
  const response = await api.get("/api/health");
  return response.data;
};

// ==========================================================
// ML MODELS AND HISTORICAL DATES
// ==========================================================

export const getModels = async () => {
  const response = await api.get("/api/models");
  return response.data;
};

export const getDates = async () => {
  const response = await api.get("/api/dates");
  return response.data;
};

// ==========================================================
// FLOOD PREDICTION
// ==========================================================

export const predictFlood = async (date, model) => {
  const response = await api.post("/api/predict", {
    date,
    model,
  });

  return response.data;
};

// ==========================================================
// ENVIRONMENTAL DATA
// ==========================================================

export const getEnvironment = async (date) => {
  const response = await api.get("/api/environment", {
    params: { date },
  });

  return response.data;
};

// ==========================================================
// SPATIAL HAZARD ASSESSMENT
// ==========================================================

export const getHazardMap = async (date, model) => {
  const response = await api.get("/api/map", {
    params: { date, model },
  });

  return response.data;
};

export const getSpatialSummary = async (date, model) => {
  const response = await api.get("/api/spatial-summary", {
    params: { date, model },
  });

  return response.data;
};

export const getVillageHazards = async (
  date,
  model,
  limit = 1237
) => {
  const response = await api.get("/api/villages", {
    params: { date, model, limit },
  });

  return response.data;
};

// ==========================================================
// HISTORICAL FLOOD EVENTS
// ==========================================================

export const getFloodEvents = async () => {
  const response = await api.get("/api/flood-events");
  return response.data;
};

// ==========================================================
// MODEL PERFORMANCE
// ==========================================================

export const getModelPerformance = async () => {
  const response = await api.get("/api/model-performance");
  return response.data;
};

// ==========================================================
// LIVE MONITORING
// ==========================================================

export const getLivePredictions = async () => {
  const response = await api.get("/api/live/predictions");
  return response.data;
};

export const getLiveEnvironment = async (model) => {
  const response = await api.get("/api/live/environment", {
    params: { model },
  });

  return response.data;
};

export const getLiveWeather = async () => {
  const response = await api.get("/api/live/weather");
  return response.data;
};

export const getLiveDataQuality = async () => {
  const response = await api.get("/api/live/data-quality");
  return response.data;
};

export const getLiveAlerts = async () => {
  const response = await api.get("/api/live/alerts");
  return response.data;
};

export const getPipelineStatus = async () => {
  const response = await api.get("/api/live/pipeline-status");
  return response.data;
};

// ==========================================================
// LIVE SPATIAL ASSESSMENT
// ==========================================================

export const getLiveMap = async (model) => {
  const response = await api.get("/api/live/map", {
    params: { model },
  });

  return response.data;
};

export const getLiveVillages = async (model) => {
  const response = await api.get("/api/live/villages", {
    params: { model },
  });

  return response.data;
};

export const getLiveSummary = async (model) => {
  const response = await api.get("/api/live/summary", {
    params: { model },
  });

  return response.data;
};

export default api;