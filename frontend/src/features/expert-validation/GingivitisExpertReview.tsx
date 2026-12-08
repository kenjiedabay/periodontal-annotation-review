import { useEffect, useState } from "react";
import {
  blankAssessment,
  post,
  validationAuth,
  validationRequest,
  VALIDATION_API,
  type Case,
  type Study,
} from "./expertValidation";
import { GingivitisPipelineReport } from "../../components/PipelineReport";
import type {
  GingivitisPreviewResponse,
  MioPreviewResponse,
} from "../../types";
import "./ExpertStudyWorkspace.css";

type Props = {
  token: string;
  accountName: string;
  study: Study;
  onExit: () => void;
  imageSet?: "perio" | "gingivitis";
  onImageSetChange?: (value: "perio" | "gingivitis") => void;
};
type Answers = {
  regions: string;
  missing: string;
  falsePositive: string;
  grades: string;
  usability: string;
};
const emptyAnswers = (): Answers => ({
  regions: "",
  missing: "",
  falsePositive: "",
  grades: "",
  usability: "",
});
function assessment(a: Answers) {
  return {
    ...blankAssessment(),
    assessability: "assessable",
    quality: "suitable",
    uncertainty_reasons: [],
    cej_rule_confirmed: true,
    quiz_answers: {
      evaluation_mode: "model_output_only",
      region_detection: a.regions,
      missing_regions: a.missing,
      false_positive_regions: a.falsePositive,
      mgi_category_accuracy: a.grades,
      output_usability: a.usability,
    },
    teeth: [],
  };
}

const MODEL_API = ((import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") || "http://127.0.0.1:8000");
async function readJsonResponse(response: Response, label: string) {
  const text = await response.text();
  if (!text.trim()) throw new Error(`${label} returned an empty response (HTTP ${response.status}).`);
  try { return JSON.parse(text); } catch { throw new Error(`${label} returned invalid JSON (HTTP ${response.status}).`); }
}
async function modelImageBlob(url: string): Promise<Blob> {
  const source = await createImageBitmap(await fetch(url).then(response => response.blob()));
  const scale = Math.min(1, Math.sqrt(12_000_000 / (source.width * source.height)));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(source.width * scale));
  canvas.height = Math.max(1, Math.round(source.height * scale));
  canvas.getContext("2d")!.drawImage(source, 0, 0, canvas.width, canvas.height);
  source.close();
  return await new Promise<Blob>((resolve, reject) => canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error("Unable to prepare image for model inference.")), "image/jpeg", 0.88));
}
export default function GingivitisExpertReview({
  token,
  accountName,
  study,
  onExit,
  imageSet = "gingivitis",
  onImageSetChange,
}: Props) {
  const [cases, setCases] = useState<Case[]>([]);
  const [selected, setSelected] = useState<Case | null>(null);
  const [images, setImages] = useState<Record<string, string>>({});
  const [result, setResult] = useState<GingivitisPreviewResponse | null>(null);
  const [mio, setMio] = useState<MioPreviewResponse | null>(null);
  const [answers, setAnswers] = useState<Answers>(emptyAnswers);
  const [saved, setSaved] = useState<Record<string, boolean>>({});
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const request = <T,>(path: string, init?: RequestInit) =>
    validationRequest<T>(token, path, init);
  useEffect(() => {
    request<Case[]>(`/studies/${study.study_id}/cases`)
      .then((rows) => setCases(rows))
      .catch((e) => setError(String(e)));
  }, [study.study_id]);
  async function loadCase(row: Case) {
    setSelected(row);
    setResult(null);
    setMio(null);
    setAnswers(emptyAnswers());
    setMessage("");
    setError("");
    setBusy(true);
    try {
      let image = images[row.case_id];
      if (!image) {
        const response = await fetch(
          `${VALIDATION_API}/studies/${study.study_id}/cases/${row.case_id}/image`,
          { headers: validationAuth(token) },
        );
        if (!response.ok) throw new Error("Unable to load image");
        image = URL.createObjectURL(await response.blob());
        setImages((current) => ({ ...current, [row.case_id]: image! }));
      }
      const blob = await modelImageBlob(image);
      const body = new FormData();
      body.append("file", blob, `${row.case_id}.png`);
      const response = await fetch(
        `${MODEL_API}/analysis/gingivitis-preview?image_id=${encodeURIComponent(row.case_id)}`,
        { method: "POST", body },
      );
      const value = await readJsonResponse(response, "Gingivitis model");
      if (!response.ok)
        throw new Error(value.detail || "Gingivitis model output unavailable.");
      setResult(value);
      const mioBody = new FormData();
      mioBody.append("file", blob, `${row.case_id}.png`);
      const mioResponse = await fetch(
        `${MODEL_API}/analysis/mio-preview?image_id=${encodeURIComponent(row.case_id)}`,
        { method: "POST", body: mioBody },
      );
      if (mioResponse.ok) setMio(await readJsonResponse(mioResponse, "MIO model"));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }
  async function saveAnswers() {
    if (!selected) return;
    setBusy(true);
    setError("");
    try {
      await request(
        `/studies/${study.study_id}/cases/${selected.case_id}/reviews`,
        post({
          parent_id: selected.own_latest?.record_id || null,
          decision: "submitted",
          revision_reason: "Gingivitis model accuracy evaluation",
          assessment: assessment(answers),
        }),
      );
      setSaved((current) => ({ ...current, [selected.case_id]: true }));
      setMessage("Gingivitis model evaluation saved for this image.");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }
  const image = selected ? images[selected.case_id] : "";
  return (
    <main className="dv-shell ev-workspace periapical-review">
      <header className="dv-header">
        <div>
          <span className="eyebrow">GINGIVITIS MODEL EVALUATION</span>
          <h1>Choose an image to review</h1>
          <p>
            {accountName} · {cases.length} images
          </p>
        </div>
        <button onClick={onExit}>Exit</button>
      </header>
      {error && (
        <p className="dv-error" role="alert">
          {error}
        </p>
      )}
      {message && (
        <p className="dv-ok" role="status">
          {message}
        </p>
      )}
      <section className="ev-review-guide">
        <strong>Review steps</strong>
        <span>1. Choose an image</span>
        <span>2. Inspect the gingivitis upload-testing output</span>
        <span>3. Answer the region accuracy questions</span>
      </section>
      <section className="ev-case-gallery">
        <div className="ev-gallery-heading">
          <h2>Evaluation images</h2>
          {onImageSetChange && (
            <label>
              Model image set
              <select
                value={imageSet}
                onChange={(e) =>
                  onImageSetChange(e.target.value as "perio" | "gingivitis")
                }
              >
                <option value="perio">Periapical</option>
                <option value="gingivitis">Gingivitis</option>
              </select>
            </label>
          )}
        </div>
        <div className="ev-case-grid">
          {cases.map((row, index) => (
            <button
              type="button"
              className={`ev-case-card ${selected?.case_id === row.case_id ? "is-selected" : ""}`}
              key={row.case_id}
              onClick={() => void loadCase(row)}
            >
              <span>Image {index + 1}</span>
              {images[row.case_id] ? (
                <img
                  src={images[row.case_id]}
                  alt={`Evaluation image ${index + 1}`}
                />
              ) : (
                <span className="ev-case-placeholder">Click to open</span>
              )}
              {saved[row.case_id] && <strong>Evaluated</strong>}
            </button>
          ))}
        </div>
      </section>
      {selected && (
        <section className="ev-selected-review">
          <h2>Gingivitis upload-testing model output</h2>
          {busy && <p role="status">Running gingivitis models…</p>}
          {image && result?.model_status === "available" && (
            <GingivitisPipelineReport
              result={result}
              mio={mio}
              imageName={selected.case_id}
              imageSrc={image}
              clinicalOutputOnly
            />
          )}
          {result && result.model_status !== "available" && (
            <p role="status">Gingivitis model output unavailable.</p>
          )}
          <section className="ev-output-questions">
            <h3>Gingivitis model accuracy</h3>
            <label>
              Are the detected gingival regions correct?
              <select
                value={answers.regions}
                onChange={(e) =>
                  setAnswers((a) => ({ ...a, regions: e.target.value }))
                }
              >
                <option value="">Select an answer</option>
                <option value="correct">Correct</option>
                <option value="needs_adjustment">Needs adjustment</option>
                <option value="not_assessable">Not assessable</option>
              </select>
            </label>
            <label>
              Are any regions missing?
              <select
                value={answers.missing}
                onChange={(e) =>
                  setAnswers((a) => ({ ...a, missing: e.target.value }))
                }
              >
                <option value="">Select an answer</option>
                <option value="none">None</option>
                <option value="some">Some regions missing</option>
                <option value="uncertain">Uncertain</option>
              </select>
            </label>
            <label>
              Are any false-positive regions present?
              <select
                value={answers.falsePositive}
                onChange={(e) =>
                  setAnswers((a) => ({ ...a, falsePositive: e.target.value }))
                }
              >
                <option value="">Select an answer</option>
                <option value="none">None</option>
                <option value="some">False-positive regions present</option>
                <option value="uncertain">Uncertain</option>
              </select>
            </label>
            <label>
              Are the MGI categories reasonable?
              <select
                value={answers.grades}
                onChange={(e) =>
                  setAnswers((a) => ({ ...a, grades: e.target.value }))
                }
              >
                <option value="">Select an answer</option>
                <option value="correct">Reasonable</option>
                <option value="needs_adjustment">Needs adjustment</option>
                <option value="not_assessable">Not assessable</option>
              </select>
            </label>
            <label>
              Is the output usable for evaluation?
              <select
                value={answers.usability}
                onChange={(e) =>
                  setAnswers((a) => ({ ...a, usability: e.target.value }))
                }
              >
                <option value="">Select an answer</option>
                <option value="usable">Usable</option>
                <option value="needs_adjustment">Needs adjustment</option>
                <option value="not_assessable">Not assessable</option>
              </select>
            </label>
            <button
              className="ev-primary"
              disabled={busy || !result || saved[selected.case_id]}
              onClick={() => void saveAnswers()}
            >
              {saved[selected.case_id]
                ? "Evaluation saved"
                : "Save accuracy evaluation"}
            </button>
          </section>
        </section>
      )}
    </main>
  );
}
