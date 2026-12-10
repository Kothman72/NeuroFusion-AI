# NeuroFusion AI - Models, Conditions and Health Guidance

> **Important.** NeuroFusion AI is a research and educational project. None of its models is a medical device, none has been
> clinically validated, and nothing in this document or in the app is a diagnosis, a prescription, or a treatment recommendation.
> A model output is a statistical pattern match, not a medical finding. Only a qualified healthcare professional can
> diagnose a condition or decide on treatment. **If you have symptoms or worries, see a doctor - do not wait for, or rely on, this software.**

**Contents**

1. [Overview of the integrated models](#1-overview-of-the-integrated-models)
2. [Epilepsy type classifier](#2-epilepsy-type-classifier)
3. [Clinical stroke risk predictor](#3-clinical-stroke-risk-predictor)
4. [Brain CT stroke classifier](#4-brain-ct-stroke-classifier)
5. [Alzheimer's MRI classifier](#5-alzheimers-mri-classifier)
6. [Brain tumor MRI classifier](#6-brain-tumor-mri-classifier)
7. [Multimodal assessment](#7-multimodal-assessment)
8. [How results and guidance are presented](#8-how-results-and-guidance-are-presented)
9. [When the result is uncertain or unavailable](#9-when-the-result-is-uncertain-or-unavailable)
10. [Emergency warning signs](#10-emergency-warning-signs)
11. [Limitations](#11-limitations)
12. [Sources for general medical information](#12-sources-for-general-medical-information)

---

## 1. Overview of the integrated models

| # | Subsystem | Condition(s) | Data modality | Model type | Output classes |
| --- | --- | --- | --- | --- | --- |
| 1 | Epilepsy Type Classifier | Epilepsy and its type | Tabular clinical / seizure-history features (33) | Machine learning: scikit-learn pipeline with `HistGradientBoostingClassifier` | Focal, Generalized, Structural, Unknown Epilepsy, No Epilepsy |
| 2 | Clinical Stroke Risk Predictor | Cerebral stroke **risk** | Tabular clinical data (10 features) | Machine learning: soft-voting ensemble of spline logistic regression + HistGradientBoosting + XGBoost | No stroke / Stroke (risk probability) |
| 3 | Brain CT Stroke Classifier | Stroke (hemorrhagic / ischemic) | Brain CT slice, 128x128 grayscale | Deep learning: Keras CNN | Bleeding, Ischemia, Normal |
| 4 | Alzheimer's MRI Classifier | Alzheimer's disease / dementia stage | Brain MRI slice, 128x128 RGB | Deep learning: Keras CNN | NonDemented, VeryMildDemented, MildDemented, ModerateDemented |
| 5 | Brain Tumor MRI Classifier | Brain tumor type | Brain MRI, 224x224 RGB, T1 / T1C+ / T2 sequences | Deep learning: Keras CNN | 30 classes = 10 categories x 3 MRI sequences |

### Modalities at a glance

| Modality | Used by | Notes |
| --- | --- | --- |
| **EEG** (electroencephalography) | Epilepsy classifier - *indirectly* | The model does **not** read raw EEG signals. It uses the tabular "EEG-free" epilepsy feature dataset (clinical and seizure-history features). EEG is the test a neurologist uses to evaluate epilepsy; this app cannot replace it. |
| **MRI** | Alzheimer's classifier (128x128), brain tumor classifier (224x224; T1, T1C+, T2) | Single 2D slices / images. |
| **CT** | Brain CT stroke classifier (128x128 grayscale) | Single axial slice. |
| **Clinical / tabular data** | Epilepsy classifier, clinical stroke risk predictor | Forms of clinical values, no images. |

All five models are independent. They were trained separately, on different public datasets, and are **not** jointly trained.

Quality figures quoted below come from the bundled training notebooks and metadata (`models/`, `notebooks/`). They describe
performance on the training datasets only; real-world performance on other scanners, hospitals and populations is unknown and
is expected to be lower.

---

## 2. Epilepsy type classifier

**Purpose.** Suggests which broad epilepsy category a described seizure history resembles, or that it resembles none.

**Modality / inputs.** No images. A form with 33 clinical features: demographics (age, sex, weight, height), seizure
characteristics (frequency, duration, onset type, aura, loss of consciousness, muscle stiffness, jerky movements, blank stares, eye
rolling, post-seizure confusion), triggers (stress, sleep loss, flashing lights, loud sounds, fever, missed medication), history
(family history, head injury, brain tumor, stroke, genetic disorder, developmental delay, birth complications, CNS infection,
medication status, alcohol / drug use, drug-resistant seizures) and imaging summaries (MRI/CT result, structural abnormality).

**Classes.** Focal Epilepsy, Generalized Epilepsy, Structural Epilepsy, Unknown Epilepsy, No Epilepsy.

**Model.** scikit-learn preprocessing pipeline plus `HistGradientBoostingClassifier`, trained on 16,000 rows (Kaggle epilepsy
feature dataset) with a 4,000-row exploratory holdout.

**Recorded performance (holdout, exploratory).** Accuracy 0.914, macro F1 0.868; cross-validated macro F1 0.870. The *Unknown
Epilepsy* class is the weakest (precision about 0.45), so that label is shown with an extra caution. The holdout was inspected
during development and is not an independent external test.

### Epilepsy - general medical information

Epilepsy is a chronic neurological condition characterised by a tendency to have recurrent, unprovoked seizures caused by
abnormal bursts of electrical activity in the brain. A single seizure does not necessarily mean epilepsy. Clinicians classify
seizures and epilepsy by where they start: *focal* (one area of the brain), *generalized* (both sides from the start),
*unknown onset*, and by cause (for example *structural* causes such as scarring, a tumor, a past stroke or head injury, and also
genetic, infectious, metabolic or immune causes). Epilepsy can begin at any age.

### Common symptoms

* Temporary confusion or a staring spell; loss of awareness.
* Uncontrollable jerking of the arms and legs; stiffening of muscles; falls.
* Unusual sensations before a seizure (an "aura"): odd smells, tastes, fear, a rising feeling in the stomach, flashing lights.
* Brief lapses (absence seizures), eye fluttering or rolling, repeated automatic movements such as lip smacking.
* Drowsiness, headache, confusion or soreness after a seizure.

### Treatment approaches (general information only)

Treatment is individual and is chosen by a neurologist after clinical evaluation, usually including an EEG and brain imaging.
Approaches that clinicians commonly consider include:

* anti-seizure medication, which controls seizures in many people;
* epilepsy surgery or neurostimulation devices when medicines are not enough and a seizure focus can be treated;
* dietary therapy (for example ketogenic diets) in selected cases, supervised by specialists;
* treating an underlying cause, and regular follow-up and review.

### Recommendations (general health guidance)

* Arrange a consultation with a doctor or neurologist for any seizure, unexplained loss of awareness, or recurrent staring or
  jerking episodes - especially a first seizure.
* Keep a seizure diary (date, time, duration, what happened before and after, possible triggers) and bring it to appointments.
* Common triggers include lack of sleep, stress, alcohol, missed medication and, in some people, flashing lights. Regular sleep and
  following your doctor's advice about medicines are generally important.
* Never stop or change prescribed medication without talking to your doctor.
* Discuss safety topics (driving rules, swimming, bathing, heights, work) with your care team.
* Tell people around you what to do during a seizure: stay calm, protect the person from injury, do not put anything in the
  mouth, time the seizure, and place the person on their side after the jerking stops.
* Call emergency services if a seizure lasts more than 5 minutes, repeats without recovery in between, occurs in water, causes
  injury, happens during pregnancy, or is a person's first seizure with breathing difficulty.

### How to read the output

* **No Epilepsy** means the entered features did not resemble the epilepsy classes in the training data. It does **not** exclude
  epilepsy; a normal result never replaces medical review of real seizures.
* **A type label** (Focal, Generalized, Structural) is a hint for discussion with a clinician, not a classification of your
  condition. Seizure type is established with EEG, imaging and clinical history.
* **Unknown Epilepsy** is the least reliable output; treat it as "unclear - needs a specialist".

---

## 3. Clinical stroke risk predictor

**Purpose.** Estimates the relative likelihood of stroke from routine clinical and lifestyle data, as a screening-style risk
indicator. It does **not** detect a stroke that is happening.

**Modality / inputs.** Tabular data only: gender, age, hypertension, heart disease, ever married, work type, residence type,
average glucose level, BMI, smoking status.

**Model.** Soft-voting ensemble of a spline-based logistic regression, `HistGradientBoostingClassifier` and XGBoost, with two
selectable decision thresholds:

| Mode | Threshold | Recall | Precision | Meaning |
| --- | --- | --- | --- | --- |
| Balanced | 0.086 | 0.19 | 0.09 | Fewer alerts, most strokes missed |
| Screening | 0.028 | 0.72 | 0.07 | More alerts, many of them false alarms |

ROC AUC on the test split is 0.84 (cross-validated 0.87). The dataset is highly imbalanced (about 1.8 % strokes), so precision
is low in every mode: **most high-risk flags are false alarms and most low-risk results are not guarantees.** The default 0.5
threshold flags no one, which is why the app uses lowered thresholds.

### Stroke - general medical information

A stroke occurs when blood supply to part of the brain is interrupted (*ischemic*, about 85 % of cases) or a blood vessel in
the brain bursts (*hemorrhagic*). A *transient ischemic attack* (TIA, "mini-stroke") causes the same symptoms for a short
time and is a warning sign of a possible later stroke. Stroke is a medical emergency; speed of care strongly influences
recovery.

Established risk factors include: high blood pressure (the most important), diabetes / high blood sugar, heart disease
(especially atrial fibrillation), smoking, obesity, high cholesterol, older age, physical inactivity, excessive alcohol and a
family history.

### Common symptoms (FAST)

* **F**ace drooping on one side.
* **A**rm or leg weakness or numbness, typically on one side.
* **S**peech difficulty: slurred, confused or lost speech.
* **T**ime to call emergency services immediately.

Other sudden symptoms: loss of vision in one or both eyes, double vision, dizziness or loss of balance, confusion, and a
sudden, severe headache with no known cause.

### Treatment approaches (general information only)

* **Emergency care** in hospital, after brain imaging, decided by the stroke team. For ischemic stroke this can include
  clot-dissolving medicine or clot removal within a limited time window; for hemorrhagic stroke, controlling bleeding and
  pressure, sometimes surgery.
* **Rehabilitation** (physiotherapy, speech and occupational therapy).
* **Prevention** managed by a doctor: control of blood pressure, blood sugar and cholesterol, treatment of heart-rhythm problems,
  and lifestyle changes.

### Recommendations (general health guidance)

* **Sudden stroke symptoms: call your local emergency number immediately. Do not wait, do not drive yourself, and do not use
  this app.**
* A raised risk output is a reason to book a routine check-up with a doctor, who can measure blood pressure, glucose, cholesterol and heart
  rhythm and assess your real risk.
* Generally helpful habits: do not smoke, limit alcohol, stay physically active, keep a healthy weight, eat a balanced diet low
  in salt, and attend regular blood pressure and diabetes checks.
* A low-risk output does not mean you are safe; the model misses many strokes. Pay attention to symptoms regardless of the score.

---

## 4. Brain CT stroke classifier

**Purpose.** Separates a single brain CT slice into signs resembling hemorrhagic stroke (bleeding), ischemic stroke, or normal.

**Modality / inputs.** One axial brain CT slice (PNG, JPG, BMP or TIFF), converted to 128x128 grayscale and scaled to 0-1.
A preprocessing preview is shown in the app.

**Classes.** Bleeding, Ischemia, Normal.

**Model.** Convolutional neural network (Keras / TensorFlow). Validation accuracy 86.6 % on 1,775 images.

### Disease information, symptoms, treatment

See [section 3](#3-clinical-stroke-risk-predictor) for stroke background, symptoms (FAST) and general treatment approaches.
In addition:

* **Bleeding (hemorrhagic).** Bleeding inside or around the brain. Often presents with a sudden severe headache, vomiting,
  reduced consciousness, and weakness. Care is delivered in hospital, may involve blood-pressure control, reversal of
  blood thinners and sometimes surgery.
* **Ischemia (ischemic).** A blocked blood vessel. On CT the changes can be subtle, especially in the first hours; a normal CT
  does not exclude an early ischemic stroke, and doctors often add MRI or vessel imaging.
* **Normal.** No pattern the model associates with stroke. This does not exclude stroke or any other disease.

### Recommendations

* A CT is only useful in the context of symptoms and a radiologist's report. If the scan is real and belongs to a person with
  sudden neurological symptoms, they need emergency care now, regardless of what this app says.
* If an image is flagged *Bleeding* or *Ischemia*: treat it as a prompt to have the scan reviewed urgently by a radiologist
  or neurologist - not as a diagnosis.
* If *Normal*: the scan still needs to be interpreted by a professional if there are symptoms.

---

## 5. Alzheimer's MRI classifier

**Purpose.** Estimates a dementia stage pattern from a brain MRI slice and shows confidence and uncertainty (top class,
runner-up, probability distribution). Results can be exported as TXT / JSON.

**Modality / inputs.** One brain MRI slice (JPG / PNG), resized to 128x128 RGB.

**Classes.** NonDemented, VeryMildDemented, MildDemented, ModerateDemented.

**Model.** Convolutional neural network (Keras / TensorFlow). The training log (`models/alzheimer/training_log.csv`) shows
about 98.6 % validation accuracy after 30 epochs on the public Augmented Alzheimer MRI Dataset (6,435 images, Kaggle). Because
the dataset is augmented and slice-based, this figure is probably optimistic and real clinical performance will be lower. The *System & Models* page plots the full history.

### Alzheimer's disease - general medical information

Alzheimer's disease is the most common cause of dementia, a progressive decline in memory, thinking and everyday functioning.
It involves the gradual build-up of abnormal proteins in the brain and loss of nerve cells. Risk rises with age; genetics,
cardiovascular health, head injury, hearing loss, depression and social isolation also play a role. Dementia has several
causes (vascular dementia, Lewy body dementia, frontotemporal dementia and others) and some memory problems are caused by
treatable conditions (thyroid disease, vitamin B12 deficiency, depression, medication effects, infection).

Diagnosis is clinical: history from patient and family, cognitive tests, blood tests, brain imaging and sometimes
spinal-fluid or PET tests. **A single MRI slice cannot diagnose Alzheimer's disease.**

### Common symptoms

* Memory loss that disrupts daily life, particularly forgetting recent events or repeating questions.
* Difficulty planning, solving problems or completing familiar tasks.
* Confusion about time or place; getting lost.
* Language problems (finding words), misplacing things, poor judgment.
* Mood or personality changes, withdrawal, anxiety or suspicion.
* In later stages: trouble recognising people, with walking, swallowing and self-care.

### Treatment approaches (general information only)

There is currently no cure for most causes of dementia, but a care team may use:

* medicines that can ease some symptoms or, in some countries and selected patients, newer treatments that target amyloid
  protein - these are decided only by a specialist;
* management of other conditions (blood pressure, diabetes, hearing, mood, sleep);
* cognitive and occupational support, structured routines and home-safety measures;
* support and education for carers, and planning ahead (legal, financial and care decisions).

### Recommendations (general health guidance)

* If you or a family member have persistent memory or thinking changes, book an appointment with a primary-care doctor, who can
  rule out reversible causes and refer you to a memory clinic, neurologist or geriatrician.
* Bring a trusted family member, and a list of current medicines and recent changes you noticed.
* Habits associated with brain health: regular physical activity, a balanced diet, controlling blood pressure and diabetes, not
  smoking, limited alcohol, treating hearing loss, staying socially and mentally active, and good sleep.
* *NonDemented* does not mean memory is healthy; *VeryMildDemented* is hard to distinguish even for clinicians and should
  especially not cause alarm without professional assessment.
* If someone with dementia is in danger, becomes suddenly more confused, or is a risk to themselves, seek urgent help.

---

## 6. Brain tumor MRI classifier

**Purpose.** Recognises which brain tumor category (or normal / other) and which MRI sequence an image resembles.

**Modality / inputs.** One brain MRI image (JPG / PNG / BMP), resized to 224x224 RGB, in T1, T1 with contrast (T1C+) or T2
sequences.

**Classes (30 = 10 categories x 3 sequences).** Astrocytoma, Ependymoma, Glioma, Hemangiopericytoma, Meningioma, Neurocytoma,
Normal, Oligodendroglioma, Other, Schwannoma - each with T1, T1C+ and T2 (e.g. `Meningioma T1C+`). The top-3 predictions are shown.

**Model.** Sequential convolutional neural network (Keras / TensorFlow), trained with a 70 / 15 / 15 stratified split and early stopping.
Scores are model outputs, **not** calibrated probabilities of disease, and the network always picks one of its classes, even for
an unrelated image. See the training notebook for evaluation details.

### Brain tumors - general medical information

A brain tumor is an abnormal growth of cells in or around the brain. Tumors can be *primary* (start in the brain or its
coverings) or *metastatic* (spread from elsewhere), and *benign* or *malignant* - but even slow-growing tumors can cause
problems through pressure on the brain. Brief descriptions of the categories in the model:

| Category | General description |
| --- | --- |
| Astrocytoma | Tumor of star-shaped glial cells; grades range from slow-growing to aggressive |
| Ependymoma | Arises from cells lining the brain's fluid spaces (ventricles) or spinal canal |
| Glioma | Umbrella term for tumors of glial (supporting) cells, including astrocytoma and oligodendroglioma |
| Hemangiopericytoma | Rare tumor of the brain's coverings, related to solitary fibrous tumor |
| Meningioma | Tumor of the meninges (brain coverings); often slow-growing and frequently benign |
| Neurocytoma | Rare, usually low-grade tumor of nerve cells, often near the ventricles |
| Oligodendroglioma | Glioma from oligodendrocytes, often in the cerebral hemispheres |
| Schwannoma | Usually benign tumor of nerve sheath cells (e.g. the hearing / balance nerve) |
| Other | Tumor or abnormality not in the listed categories |
| Normal | No tumor pattern recognised by the model |

Only a biopsy or surgical specimen examined by a pathologist, together with imaging by specialists, can establish a tumor's
type and grade.

### Common symptoms

Symptoms depend on tumor size and location. Often:

* new or changing headaches, especially worse in the morning or with coughing or bending;
* seizures;
* nausea and vomiting without another cause;
* weakness, numbness, balance or coordination problems;
* vision, hearing or speech changes;
* memory, concentration, personality or mood changes.

### Treatment approaches (general information only)

Chosen by a multidisciplinary team (neurosurgery, neuro-oncology, radiology, radiotherapy), they can include observation with
regular scans, surgery, radiotherapy / radiosurgery, drug therapy (including chemotherapy or targeted therapy), supportive
care (e.g. for swelling or seizures), and rehabilitation. The choice depends on type, grade, location, molecular findings and
the patient's overall health.

### Recommendations (general health guidance)

* See a doctor promptly if you have persistent, unexplained neurological symptoms, a new type of headache, or a seizure.
  Seek emergency care for sudden severe headache, repeated vomiting with drowsiness, sudden weakness or loss of consciousness.
* A positive tumor-category result is a reason to have the actual scans reviewed by a radiologist and neurologist or
  neurosurgeon - **not** a diagnosis, and no reason for panic. Many findings turn out to be harmless, and many tumors are treatable.
* A *Normal* result does not rule out a tumor.
* Bring original imaging (DICOM / disc) and reports to your appointment.

---

## 7. Multimodal assessment

The *Multimodal Assessment* page runs any combination of the five models on one case and produces a combined JSON / TXT
report. It is **late fusion**: it displays independent model outputs side by side. It is not a jointly trained diagnostic model,
agreement between models does not increase certainty in a medically meaningful way, and disagreement is not informative about
the patient. The report carries the same disclaimer as the individual pages.

---

## 8. How results and guidance are presented

For every model result the application follows this policy (and documentation, exports and any new feature should do the same):

1. **Show the model's finding with its uncertainty** - top class, confidence, runner-up or full probability distribution
   - always worded as a *model output* / *possible pattern*, never as "you have X".
2. **Show the disease-specific general information** from sections 2-6: what the condition is, common symptoms, general
   treatment approaches and general health recommendations.
3. **State the next step clearly:**
   * Result flagged (any class other than *Normal* / *NonDemented* / *No Epilepsy* / *No stroke*): *"This is not a diagnosis.
     Please discuss this result and any symptoms with a doctor. Share the underlying scans or clinical records with
     them."*
   * Result not flagged: *"A normal result does not rule out disease. If you have symptoms, see a doctor."*
   * Emergency warning signs ([section 10](#10-emergency-warning-signs)) override everything: *seek emergency care now.*
4. **Never** state a definitive diagnosis, recommend a specific drug or dose, advise starting, stopping or changing treatment,
   or suggest that the output replaces a medical examination.
5. **Always show the disclaimer** (below) with every result and in every exported report.

> **Disclaimer text.** *Research and educational use only. This tool is not a medical device and does not provide a medical
> diagnosis, treatment or prescription. Its outputs can be wrong. Always consult a qualified healthcare professional about
> your health. In an emergency, contact your local emergency services immediately.*

---

## 9. When the result is uncertain or unavailable

The user must be told to **consult a qualified healthcare professional or visit a doctor for proper medical evaluation** whenever:

* the top prediction has low confidence or the top two classes are close (for example when no class reaches a clear majority of
  the probability);
* the prediction is the *Unknown Epilepsy* class, which is known to have low precision;
* the uploaded image is unreadable, unsuitable (not a brain CT / MRI, wrong sequence, low resolution, non-axial, heavily
  compressed, photographed screen) or the model reports a value outside its trained input range;
* the model file is missing, fails to load, or returns an error or non-finite scores;
* input values are missing, out of the training range, or inconsistent;
* general information for a given class is not available;
* different models give conflicting results in the multimodal report;
* the user has symptoms that do not match the result, or is simply worried.

Suggested wording: *"The system could not produce a reliable result or recommendation. This does not mean that nothing is
wrong. Please consult a doctor or another qualified healthcare professional for proper evaluation."*

---

## 10. Emergency warning signs

Contact local emergency services **immediately** - do not use this software - for:

* sudden face drooping, arm or leg weakness, or speech difficulty (possible stroke);
* sudden severe headache ("worst headache of life"), sudden loss of vision, or sudden confusion or trouble walking;
* a seizure lasting over 5 minutes, repeated seizures without recovery, a seizure after head injury, in water or with injury,
  or a first-ever seizure with difficulty breathing;
* loss of consciousness, or a head injury with drowsiness, repeated vomiting or worsening confusion;
* a person with dementia or brain disease who is in immediate danger, or anyone at risk of harming themselves
  (contact local emergency services or a crisis line).

---

## 11. Limitations

* Research prototypes trained on public datasets; no clinical, regulatory or prospective validation.
* Datasets may be synthetic, curated, class-imbalanced or from limited populations; performance on real patients, other
  scanners and protocols is unknown.
* The image models see a single 2D slice or image and none of the patient's history.
* Epilepsy and stroke-risk models are tabular and depend entirely on the accuracy of the entered values.
* CNN scores are not calibrated probabilities and the models always output one of their classes, even for out-of-scope input.
* The clinical stroke model has low precision at any threshold; false alarms are expected.
* Please do not enter identifiable personal or patient data.

---

## 12. Sources for general medical information

The general information above summarises widely published patient resources. For authoritative and current information, consult:

* [World Health Organization - Epilepsy](https://www.who.int/news-room/fact-sheets/detail/epilepsy)
* [World Health Organization - Stroke / cerebrovascular accident](https://www.emro.who.int/health-topics/stroke-cerebrovascular-accident/index.html)
* [World Health Organization - Dementia](https://www.who.int/news-room/fact-sheets/detail/dementia)
* [NHS - Epilepsy](https://www.nhs.uk/conditions/epilepsy/), [Stroke](https://www.nhs.uk/conditions/stroke/), [Alzheimer's disease](https://www.nhs.uk/conditions/alzheimers-disease/), [Brain tumours](https://www.nhs.uk/conditions/brain-tumours/)
* [National Institute of Neurological Disorders and Stroke (NINDS)](https://www.ninds.nih.gov/health-information/disorders)
* [Alzheimer's Association](https://www.alz.org/) and [Epilepsy Foundation](https://www.epilepsy.com/)
