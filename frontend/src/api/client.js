const API_BASE_URL = "http://127.0.0.1:8000/api/v1";

export async function predictSpatial(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE_URL}/predict/spatial`, {
    method: "POST",
    body: formData
  });

  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload?.detail || "Prediction failed");
  }

  return payload;
}

export async function predictRppg(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE_URL}/predict/rppg`, {
    method: "POST",
    body: formData
  });

  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload?.detail || "Prediction failed");
  }

  return payload;
}

export async function predictTemporal(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE_URL}/predict/temporal`, {
    method: "POST",
    body: formData
  });

  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload?.detail || "Prediction failed");
  }

  return payload;
}

export async function predictFusion(file) {
  const formData = new FormData();
  formData.append("file", file);

  const response = await fetch(`${API_BASE_URL}/predict/fusion`, {
    method: "POST",
    body: formData
  });

  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload?.detail || "Prediction failed");
  }

  return payload;
}
