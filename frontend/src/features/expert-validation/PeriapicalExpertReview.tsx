import { useEffect, useState } from "react";
import {
  blankAssessment,
  post,
  validationAuth,
  validationRequest,
  VALIDATION_API,
  type Assessment,
  type Case,
  type Prediction,
  type Study,
} from "./expertValidation";
import PipelineReport from "../../components/PipelineReport";
import "./ExpertStudyWorkspace.css";

type Props = {
  token: string;
  accountName: string;
  study: Study;
  onExit: () => void;
  imageSet?: 'perio' | 'gingivitis';
  onImageSetChange?: (value: 'perio' | 'gingivitis') => void;
};
type Answers = {
  segmentation: string;
  missing: string;
  falsePositive: string;
  usability: string;
};
const emptyAnswers = (): Answers => ({
  segmentation: "",
  missing: "",
  falsePositive: "",
  usability: "",
});
function assessment(a: Answers): Assessment {
  return {
    ...blankAssessment(),
    assessability: "assessable",
    quality: "suitable",
    uncertainty_reasons: [],
    cej_rule_confirmed: true,
    quiz_answers: {
      evaluation_mode: "landmark_only",
      segmentation_output_evaluation: a.segmentation,
      missing_regions: a.missing,
      false_positive_regions: a.falsePositive,
      output_usability: a.usability,
    },
    teeth: [],
  };
}

export default function PeriapicalExpertReview({
  token,
  accountName,
  study,
  onExit,
  imageSet = 'perio',
  onImageSetChange,
}: Props) {
  const [cases, setCases] = useState<Case[]>([]);
  const [selected, setSelected] = useState<Case | null>(null);
  const [images, setImages] = useState<Record<string, string>>({});
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [answers, setAnswers] = useState<Answers>(emptyAnswers);
  const [saved, setSaved] = useState<Record<string, boolean>>({});
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const request = <T,>(path: string, init?: RequestInit) =>
    validationRequest<T>(token, path, init);
  useEffect(() => {
    request<Case[]>(`/studies/${study.study_id}/cases`)
      .then((rows) =>
        setCases(rows.filter((row) => row.dataset_category === "perio_kpt")),
      )
      .catch((e) => setError(String(e)));
  }, [study.study_id]);
  async function loadCase(row: Case) {
    setSelected(row);
    setPrediction(null);
    setMessage("");
    setError("");
    setAnswers(emptyAnswers());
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
      setPrediction(
        await request<Prediction>(
          `/studies/${study.study_id}/cases/${row.case_id}/predictions?preview=upload`,
          { method: "POST" },
        ),
      );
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
          revision_reason: "Model accuracy evaluation",
          assessment: assessment(answers),
        }),
      );
      setSaved((current) => ({ ...current, [selected.case_id]: true }));
      setMessage("Model accuracy evaluation saved for this image.");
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
          <span className="eyebrow">MODEL EXPERT EVALUATION</span>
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
      <section className="ev-review-guide"><strong>Review steps</strong><span>1. Choose an image</span><span>2. Inspect the upload-testing output</span><span>3. Answer the accuracy questions</span></section>
      <section className="ev-case-gallery">
        <div className="ev-gallery-heading"><h2>Evaluation images</h2>{onImageSetChange && <label>Model image set<select value={imageSet} onChange={e => onImageSetChange(e.target.value as 'perio' | 'gingivitis')}><option value="perio">Periapical</option><option value="gingivitis">Gingivitis</option></select></label>}</div>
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
          <h2>Upload-testing model output</h2>
          {busy && <p role="status">Running all upload-testing models…</p>}
          {image && prediction?.output.upload_testing && (
            <PipelineReport
              review={prediction.output.upload_testing}
              imageName={selected.case_id}
              imageSrc={image}
              clinicalOutputOnly
            />
          )}
          {prediction && !prediction.output.upload_testing && (
            <p role="status">Upload-testing result unavailable.</p>
          )}
          <section className="ev-output-questions">
            <h3>Model accuracy</h3>
            <label>
              Are the detected tooth regions correct?
              <select
                value={answers.segmentation}
                onChange={(e) =>
                  setAnswers((a) => ({ ...a, segmentation: e.target.value }))
                }
              >
                <option value="">Select an answer</option>
                <option value="correct">Correct</option>
                <option value="needs_adjustment">Needs adjustment</option>
                <option value="not_assessable">Not assessable</option>
              </select>
            </label>
            <label>
              Are any tooth regions missing?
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
              disabled={busy || !prediction || saved[selected.case_id]}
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
