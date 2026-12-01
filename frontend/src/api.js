
import axios from "axios";

const API = axios.create({
  baseURL:
    import.meta.env.VITE_API_BASE_URL ||
    "http://127.0.0.1:8000",
  timeout: 60000,
});
const CHAT_REQUEST_TIMEOUT =
  Number(import.meta.env.VITE_CHAT_REQUEST_TIMEOUT_MS) || 630000;

export const getDocuments = async () => {
  const response = await API.get("/api/documents/");
  return response.data;
};

export const uploadDocument = async (file, onUploadProgress) => {
  const formData = new FormData();
  formData.append("file", file);
  const response = await API.post(
    "/api/documents/upload",
    formData,
    { onUploadProgress }
  );
  return response.data;
};

export const deleteDocument = async (documentId) => {
  const response = await API.delete(`/api/documents/${documentId}`);
  return response.data;
};

export const getDocumentChunks = async (documentId) => {
  const response = await API.get(`/api/documents/${documentId}/chunks`);
  return response.data;
};

export const getSessions = async () => {
  const response = await API.get("/api/sessions/");
  return response.data;
};

export const createSession = async ({ title = "New Chat", documentId = null }) => {
  const response = await API.post("/api/sessions/", {
    title,
    document_id: documentId,
  });
  return response.data;
};

export const getSession = async (sessionId) => {
  const response = await API.get(`/api/sessions/${sessionId}`);
  return response.data;
};

export const deleteSession = async (sessionId) => {
  const response = await API.delete(`/api/sessions/${sessionId}`);
  return response.data;
};

export const sendChatMessage = async (sessionId, question) => {
  const response = await API.post("/api/chat/", {
    session_id: sessionId,
    question,
  }, { timeout: CHAT_REQUEST_TIMEOUT });
  return response.data;
};

export const checkBackend = async () => {
  const response = await API.get("/api/health");
  return response.data;
};

export default API;
