import './ThesisNavigation.css';
export default function ThesisNavigation({ active }: { active: string }) {
  return <nav className="thesis-navigation" aria-label="Thesis application">
    <a href="?pilot=expert-validation" aria-current={active === 'evaluation' ? 'page' : undefined}><strong>Expert Dataset Validation</strong><span>Name-based radiograph review</span></a>
    <details><summary>Tools</summary><a href="?pilot=upload-testing" aria-current={active === 'testing' ? 'page' : undefined}>Upload testing</a></details>
  </nav>;
}
