import { BrowserRouter, Route, Routes } from "react-router-dom";
import Layout from "./layouts/Layout";
import AnalysisPage from "./pages/AnalysisPage";
import DashboardPage from "./pages/DashboardPage";
import EvaluationCenterPage from "./pages/EvaluationCenterPage";
import HistoryPage from "./pages/HistoryPage";
import ModelLabPage from "./pages/ModelLabPage";
import SettingsPage from "./pages/SettingsPage";

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<DashboardPage />} />
          <Route path="/analyze" element={<AnalysisPage />} />
          <Route path="/models" element={<ModelLabPage />} />
          <Route path="/evaluation" element={<EvaluationCenterPage />} />
          <Route path="/history" element={<HistoryPage />} />
          <Route path="/settings" element={<SettingsPage />} />
          <Route path="*" element={<DashboardPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}
