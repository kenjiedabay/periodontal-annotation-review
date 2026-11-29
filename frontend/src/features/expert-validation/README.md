# Expert validation frontend

This folder contains the frontend for the authenticated, blind-first expert
validation study opened with `?pilot=expert-validation`.

## Start here

- `ExpertStudyWorkspace.tsx` - login and study workspace entry point.
- `ExpertStudyQuiz.tsx` - assigned-case queue and blind review flow.
- `ExpertStudyEditor.tsx` - expert tooth, surface, landmark, and mask annotation UI.
- `expertValidation.ts` - API URL, request helpers, and shared TypeScript types.

## Supporting screens

- `ExpertStudySetup.tsx` - study setup and registration controls.
- `ExpertStudyOverview.tsx` - study progress and workflow navigation.
- `ExpertStudyCaseControls.tsx` - case-level researcher controls.
- `ExpertStudyComparison.tsx` - released comparisons and adjudication.
- `ExpertStudyReport.tsx` - study report display.
- `ExpertStudyQuiz.css` and `ExpertStudyWorkspace.css` - feature styles.

`frontend/src/AnnotationApp.tsx` mounts this feature. Other, older annotation
and review flows remain under `frontend/src/components`, including
`ExpertAnnotationPanel.tsx`, `ExpertValidationPanel.tsx`,
`UnifiedExpertWorkflow.tsx`, `ExpertCorrectionWorkspace.tsx`, and
`DatasetValidationQueue.tsx`.
