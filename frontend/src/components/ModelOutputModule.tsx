
import type {ReactNode} from 'react';
import './clinicalOutput.css';

type Tone = 'neutral' | 'caution' | 'unavailable';

export type FieldStatus =
  'measured' | 'withheld' | 'not-produced' | 'simulation';

export type ClinicalOutputField = {
  label: string;
  headline?: string;
  value: string;
  status?: FieldStatus;
  figure?: ReactNode;
  layout?: 'full-width';
};

const STATUS_TEXT: Record<FieldStatus, string> = {
  measured: 'Model output',
  withheld: 'Needs reviewer',
  'not-produced': 'Not produced',
  simulation: 'Experimental simulation'
};

export default function ModelOutputModule({
  model,
  fields,
  tone = 'neutral',
  heading = 'Clinical output',
  hideNotProduced = false
}: {
  model: string;
  fields: ClinicalOutputField[];
  tone?: Tone;
  heading?: string;
  hideNotProduced?: boolean;
}) {
  const fieldByLabel = new Map<string, ClinicalOutputField>();

  (hideNotProduced
    ? fields.filter(
        field => (field.status ?? 'measured') !== 'not-produced'
      )
    : fields
  ).forEach(field => fieldByLabel.set(field.label, field));

  const visibleFields = Array.from(fieldByLabel.values());

  return (
    <section
      className={`co co-${tone}`}
      aria-label={`${model} clinical output`}
    >
      <header className="co-head">
        <h4>{heading}</h4>
        <span className="co-model">{model}</span>
      </header>

      {visibleFields.map(field => {
        const status = field.status ?? 'measured';

        return (
          <article
            key={field.label}
            className={`co-row co-${status}${
              field.layout === 'full-width'
                ? ' co-row-full-width'
                : ''
            }`}
          >
            {field.figure && (
              <div className="co-figure">
                {field.figure}
              </div>
            )}

            <div className="co-text">
              <span className="co-status">
                {STATUS_TEXT[status]}
              </span>

              <h5>{field.label}</h5>

              <p className="co-headline">
                {field.headline ?? field.value}
              </p>

              <details open>
                <summary>Details</summary>
                <p>{field.value}</p>
              </details>
            </div>
          </article>
        );
      })}
    </section>
  );
}
