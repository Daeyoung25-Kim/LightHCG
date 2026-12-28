## LightHCG v2 (ACRIMA-based) expanded to RIM-ONE DL analysis

<br>

#### Brief Introduction


- <p align="justify"> For better practicality and to achieve intensive additional validation, the original (ACRIMA dataset based) LightHCG framework [1] was further expanded to the analysis based on RIM-ONE DL datasets [2]. Having multiple domains and diverse environmental features, RIM-ONE DL provides a practical, imbalanced glaucomatous/non-glaucomatous retinal fundus image set for real-world medical vision AI advancements [2]. By applying LightHCG to RIM-ONE DL, it was again found that the proposed framework is fully capable of succeeding in extracting valid latent causal representations which can correspond with core causal(physical) factors of glaucoma, while enabling lightweight downstream glaucoma classification with competitive performance compared to contemporary vision models.</p>

- <p align="justify"> As a frontier model in Causal Medical Vision AI analysis, LightHCG has been aiming to go beyond spurious correlations, potentially leading to the possibility of Causal AI-based personal treatment simulation through medical images.</p>

- *Minor updates in source code, Hyperparameter settings changed for RIM-ONE DL dataset analysis. Process of overall analysis is identical to works explained in [1]

<br>

<p align="center"> <img width="515" height="476" alt="image" src="https://github.com/user-attachments/assets/6d6b553b-27c3-460c-a02c-e0e2873d6313" /> </p>

- *(RIM-ONE DL based LightHCG) Additional success in (i) retrieving latent causal mechanism of glaucoma from retinal fundus images, (ii) constructing extremely lightweight yet powerful downstream glaucoma classification model based on only latent causal representation vectors and retinal vessel representations (neovascularization representation candidates).
- *Key Difference from ACRIMA-based LightHCG analysis: Additional Process regarding Vessel Information Extraction based on Separate Model implemented (VesselExt).
---
<br>
<br>

**[1] Kim, D. (2025). LightHCG: a Lightweight yet powerful HSIC Disentanglement based Causal Glaucoma Detection Model framework. arXiv preprint arXiv:2512.02437. https://arxiv.org/abs/2512.02437**

<br>

### 1. Additional Glaucoma-related Vessel Information Extraction mechanism. (VesselExt) 
<br>
<p align="justify"> &emsp; To resolve several limitations found in the original LightHCG study [1], this research implemented an additional vessel information extraction pipeline (VesselExt) that can retrieve causal representation candidates of glaucomatous neovascularization. VesselExt consists of two stages: (i) Otsu’s method + CLAHE based vessel contrast enhancement, and a (ii) HSIC-disentanglement + VAE based latent vessel representation space retrieval.
<br>&emsp; Within the first stage of VesselExt, original retinal fundus images were preprocessed to emphasize retinal vessels and their adjacent regions. As the original LightHCG-based latent space exhibited high information concentration to the optic disc regions, retrieval of vessel characteristics regarding glaucoma-related causal neovascularization was relatively limited. Furthermore, due to the intrinsic nature of VAE in terms of limitations in boundary(edge) reconstruction and high-fidelity image generation, vessel information extraction within the retina was fundamentally insufficient in the aspect of model structure design. This research thus created a separate pipeline that solely concentrates on vessel characteristics within fundus images. Based on the fact that vessels exhibit reduced transmittance or low reflection compared to other tissues, optic contrast-based clustering was computed as a means to differentiate retinal vessels from the optic disc. Specific structures of the proposed preprocessing function can be summarized as Algorithm 2. With CLAHE contrast enhancement and Otsu’s method-based clustering(Otsu’s method based threshold computation + RETR_TREE based contour generation), regions with high reflection and transmittance, especially the optic disc regions, were classified as non-vessel contours, and were eliminated from the original retinal image for vessel information concentration (Example: Figure 1). </p>
<br>
<p align="center"> <img width="722" height="466" alt="image" src="https://github.com/user-attachments/assets/18c6cdb5-c689-4873-9270-9bcbc0ff3f54" /></p>
<p align="center"> <img width="1262" height="380" alt="image" src="https://github.com/user-attachments/assets/758fddf7-3c85-4489-bac9-9b5f6ea7a486" /></p>

<br>
<p align="justify"> &emsp; Meanwhile, within the second stage of VesselExt, a HSIC-disentanglement based VAE reconstruction with preprocessed retinal fundus images was again implemented for glaucoma-related vessel information extraction. Using the original HSIC-disentanglement framework from LightHCG without the use of causal retrieval algorithms, VesselExt attempted to return latent causal representation candidates of glaucomatous neovascularization within the retina by using its own Z<sub>2</sub> space (Z*<sub>2</sub>). Specific procedures and hyperparameter settings are demonstrated in Algorithm 3 (check [1] for specific structures and definitions).</p>

<br>
<p align="center"> <img width="577" height="431" alt="image" src="https://github.com/user-attachments/assets/879e3ba0-b476-4cb8-b44f-8448c3ec1266" /></p>

<br>
<p align="justify"> &emsp; Once fitted, Z*<sub>2</sub> results from VesselExt were considered as causal candidates that can represent neovascularization within the glaucomatous retina (tested with fitted causal adjacency matrix from LightHCG). Specifically, by replacing the insufficient representation(Z<sub>2,1</sub>) in the original LightHCG Z<sub>2</sub> subspace with candidates extracted from VesselExt’s Z*<sub>2</sub> space and re-fitting the causal adjacency matrix A within LightHCG’s GAE, each candidate’s causal strength was quantified and compared while optic cup/neuroretinal rim corresponding LightHCG causal representations and their related paths within the fitted graph autoencoder being completely fixed for analytic stability. Selecting the best VesselExt candidate with the strongest causal strength (*based on the magnitude of weights from re-fitted causal adjacency matrix A) while also considering both visual variation results of each candidate and domain knowledge, valid causal representation for glaucoma-related neovascularization was then finally decided for further downstream tasks.</p>

---
<br>
<br>

### 2. (LightHCG part) Latent Causal Representation Learning Result and the Extracted Latent Causal Graph
<br>
<p align="center"><img width="912" height="395" alt="image" src="https://github.com/user-attachments/assets/172769fb-53e8-4ae8-8b24-87b3e61761db" /></p>
<br>
<p align="justify"> &emsp; Under 500 Epochs, Total Loss and Graph Autoencoder Loss(Causal Loss) both converged with stability: L_cvae: 0.5233, L_gae: 0.0231, L_HSIC(1): -1.4915 (above figure). Regarding causal/non-causal latent space disentanglement, t-SNE analysis was computed with sklearn.manifold package’s TSNE function. Results are visualized as below: complete separation of samples based on glaucoma status (0: non-glaucoma, 1: glaucoma) achieved in Z<sub>2</sub> (causal latent space), whereas extreme entanglements found in Z<sub>1</sub>(non-causal latent space). This implies that HSIC-based latent disentanglements within LightHCG training again succeeded in separating glaucoma related causal factors and non-related image features in RIM-ONE DL, significantly enhancing the validity of extracted latent causalities found within the weighted LightHCG causal adjacency matrix.</p>
<p align="center"> <img width="900" height="800" alt="image" src="https://github.com/user-attachments/assets/94c5a6cc-2aaf-454d-b40f-97795c7c059f" /> </p>
<br>
<p align="justify"> &emsp; Meanwhile, the binarized causal adjacency matrix (top 25% criterion cutoff) extracted from the trained LightHCG model was deduced as above. Specifically latent causal graph from the extracted binary adjacency matrix exhibits a SHD of 2.0, compared to the ground truth causal DAG of glaucoma dealt in [1]. This implies that factors in causal latent space Z<sub>2</sub> from RIM-ONE DL can also be strongly interpreted as valid causal representations of ground truth physical factors in glaucoma. Furthermore, considering topological match between causal graphs, Z<sub>2,2</sub> and Z<sub>2,0</sub> were found to have strong possibility of one-to-one correspondence with optic cupping and neuroretinal rim thinning. (*Further validated in qualitative disentanglement checks) </p>

---
<br>
<br>

### 3. Visual Causal Disentanglement Checks (Qualitative analysis on causal latent space disentanglements)
<br>

- <p align="justify"> *Settings: Varied each latent causal factor from trained LightHCG while other variables being fixed. Image transformations were visualized based on the normalized difference between reconstructed images(LightHCG decoder output) generated from varying individual Z<sub>2</sub> causal features. 50 images randomly selected to check mean absolute difference generated in reconstructed images. Top 30% difference in terms of magnitude was visualized to focus on consistent changes (values under top 30% clipped to 0).</p>
<br>

<p align="center"> <img width="1262" height="627" alt="image" src="https://github.com/user-attachments/assets/7333198f-c354-4ed2-b15a-3727b027e1ba" /></p>
<p align="justify"> &emsp; Regarding Z<sub>2,0</sub> and Z<sub>2,2</sub>, each latent causal factor was found to not only incorporate latent glaucoma causal mechanisms but also highly one-to-one correspond with neuroretinal rim thinning(Z<sub>2,0</sub>) and optic cupping(Z<sub>2,2</sub>), which were also found in the original LightHCG paper based on ACRIMA datasets. Specifically, when varying values of Z<sub>2,0</sub> while other latent variables being fixed, the visualized mean absolute difference (top 30% region) areas consistently exhibited significant correspondence with the neuroretinal rim region in cropped retinal fundus images, generating a ring-shaped variation. Meanwhile, when varying values of Z<sub>2,2</sub>, center of retinal fundus images, or optic cup areas were found to be mainly affected(varied). Specifically, vertical(inferior, superior) areas were found to be significantly affected, which is a representative characteristic of optic cup enlargement in glaucoma. In contrast, Z<sub>2,1</sub> was found to correspond with non-neovascular vessel changes in glaucoma, rather than abnormal vessel transformation statuses found in neovascular glaucoma progression. Though it can be partially linked with neovascularization of the disc in glaucoma, the affected areas within qualitative Z<sub>2,1</sub> variation visualization were mainly focused on the central vertical retinal vessel. This implies that visual characteristics found in varying Z<sub>2,1</sub> can be considered as a causal representation of central blood vessel nasal shifting or thinning from severe optic cupping, rather than representations of abnormal neovascularization. This interpretation also corresponds with the previously extracted weighted causal adjacency matrix: A which illustrates a causal effect from Z<sub>2,2</sub> to Z<sub>2,1</sub>. </p>

<p align="justify"> &emsp; Thus, considering both quantitative and qualitative analysis, it was found plausible to conclude that LightHCG also succeeds in extracting the underlying latent causal mechanism of glaucoma in RIM-ONE DL, while enabling latent causal identification of neuroretinal rim status and optic cupping. Exhibiting consistent latent causal retrieval from two completely distinct retinal fundus image datasets, the LightHCG framework was again validated in terms of reliable causal-AI glaucoma diagnosis and treatment (intervention) simulations for glaucomatous retinas.
<br>&emsp; Regarding representations of neovascularization within glaucomatous retinas however, insufficiency in one-to-one correspondence was again found as in original v1, v2 works. Thus, use of VesselExt and candidates from the VesselExt pipeline latent space were additionally incorporated to establish intensive causal validity.</p>

---

<br>
<br>

### 4. VesselExt-based glaucoma-related vessel information extraction results (VesselExt part)
<br>
<br>
<p align="center"><img width="1137" height="322" alt="image" src="https://github.com/user-attachments/assets/404f1dfe-b6b1-4176-a3ff-d6da02d761f2" /></p>
<p align="center"><img width="800" height="500" alt="image" src="https://github.com/user-attachments/assets/35089859-7365-4ad5-ac74-175956c53931" /></p>

<br>
<p align="center"><img width="532" height="381" alt="image" src="https://github.com/user-attachments/assets/a347aca9-33ce-472f-8e37-e0ce49a517c9" /></p>
<br>
<p align="justify"> &emsp; Based on the process summarized in Algorithm 4, each candidate from the VesselExt Z*<sub>2</sub> space was thoroughly tested after successful convergence in both reconstruction and HSIC disentanglement tasks of VesselExt was achieved (above figure). Comparing causal strengths of each Z*<sub>2,j</sub> from re-fitted causal adjacency matrix A, Z*<sub>2,2</sub> variable of VesselExt exhibited the highest value(magnitude) of 0.28 among all candidates. In qualitative visual checks, varying Z*<sub>2,2</sub> with others fixed exhibited consistent changes along the left neuroretinal rim and variations on either side of the central retinal vessel (Figure 2), which are both representative features of NVD in the retinal fundus images [6][7]. Furthermore, when also considering that causal strengths from LightHCG’s Z<sub>2,0</sub> and Z<sub>2,2</sub> to Z*<sub>2,2</sub> variables were all below the binarization threshold(=0.1) from the original LightHCG analysis (non-significant causality), which also aligns with the fact that neovascularization in glaucoma is separated from the optic disc transformation mechanism, it was found plausible to conclude that Z*<sub>2,2</sub> values from VesselExt can be treated as the most suitable candidate for causal representations of glaucomatous neovascularization. Thus, in downstream tasks, Z*<sub>2,2</sub> was also used as input for causal glaucoma detections, and even considered as direct replacements of Z<sub>2,1</sub> in intervention (treatment) analysis simulations within the glaucomatous eye. </p>

<p align="center"><img width="1012" height="267" alt="image" src="https://github.com/user-attachments/assets/8eabc4ab-afe7-43d7-b4c6-441ec9404cb9" /></p>

---

<br>
<br>

### 5. Downstream Model Evaluation for Glaucoma Classification
<br>

<p align="justify"> &emsp; After checking validity of using LightHCG in RIM-ONE DL, a LightHCG encoder + VesselExt encoder + 2-layer DNN structured model was implemented for downstream glaucoma classification tasks to further validate the advantage of using causal AI approaches in conventional vision model tasks. Unlike settings in the ACRIMIA based LightHCG v1 analysis, mean vectors and log standard deviation vectors from Z<sub>2</sub> space of LightHCG and Z*<sub>2,2</sub> from VesselExt were both used as input for uncertainty quantification (Input dimension: N x 8). After training being complete under settings explained in TABLE I, the LightHCG-based downstream model was tested based on the RIM-ONE DL random split test dataset. Results were deduced as in TABLE II. With an AUC Score of 93.41% and a Sensitivity Score of 90.38%, the proposed framework was found to outperform Accuracy, F1-score, and AUC metrics from representative (contemporary) transfer learning-based CNN models or ViT reported within RIM-ONE DL based experiments dealt in previous works [3][4][5]. (Metrics from [3] and [5] were cited based on experimental results from ‘non-augmented’ train data). Considering that the LightHCG + VesselExt based downstream glaucoma classification model only uses 0.6%~2.7% parameters of most contemporary vision models (except for MobileNet: 15.6289% ~ 21.9912%), use of latent causal representations extracted from the LightHCG encoder in terms of higher efficiency and reliability was again validated under RIM-ONE DL (TABLE III). In other words, LightHCG framework was again found suitable for both causal intervention analysis (treatment simulations) and extremely lightweight glaucoma diagnosis tasks. </p>
<br>
<p align="center"> <img width="575" height="227" alt="image" src="https://github.com/user-attachments/assets/f82163eb-a0c7-4e81-b795-00b43a532b74" /></p>
<p align="center"> <img width="730" height="432" alt="image" src="https://github.com/user-attachments/assets/d0687a0d-0947-4429-98de-5398a2e57826" /></p>
<p align="center"> <img width="797" height="362" alt="image" src="https://github.com/user-attachments/assets/4ec54962-b4b4-4753-a6f9-4b269ef62b10" /></p>
<p align="center"> <img width="1007" height="662" alt="image" src="https://github.com/user-attachments/assets/fa1db6e8-867b-49b4-85a2-3535326413fa" /></p>
<br>
<p align="justify"> &emsp; Furthermore, within checking downstream task performance, the LightHCG + VesselExt-based DNN model exhibited balanced False Positives(FP) and False Negatives(FN) cases in test data predictions, which is a characteristic also found in the original ACRIMA based LightHCG analysis(lighthcg_v2) [1]. This implies that implementation of LightHCG based downstream models for glaucoma classification tasks highly guarantees the prohibition of both misclassification of non-glaucomatous retinas to glaucomatous states and misclassification of glaucomatous retinas to non-glaucomatous states, compared to conventional methods dealt in related works, which were relatively focused on False Negative reductions.</p>

---
<br>

### Reference

[1] Kim, D. (2025). LightHCG: a Lightweight yet powerful HSIC Disentanglement based Causal Glaucoma Detection Model framework. arXiv preprint arXiv:2512.02437.

[2] Batista, Francisco José Fumero, et al. "Rim-one dl: A unified retinal image database for assessing glaucoma using deep learning." Image Analysis and Stereology 39.3 (2020): 161-167.

[3] Atia, Azza, et al. "A hybrid dual-stream CNN framework with dynamic data augmentation and improved Manta Ray Foraging Optimization for robust glaucoma detection." Scientific Reports 16.1 (2026): 12701.

[4] Hwang, Elizabeth E., et al. "Multi-dataset comparison of vision transformers and convolutional neural networks for detecting glaucomatous optic neuropathy from fundus photographs." Bioengineering 10.11 (2023): 1266.

[5] Manohar, Gyanendar, and Ruairi O'Reilly. "InceptionCaps: A Performant Glaucoma Classification Model for Data-Scarce Environment." 2023 31st Irish Conference on Artificial Intelligence and Cognitive Science (AICS). IEEE, 2023.

[6] Pichi, Francesco, et al. "Wide-field optical coherence tomography angiography for the detection of proliferative diabetic retinopathy." Graefe's Archive for Clinical and Experimental Ophthalmology 258.9 (2020): 1901-1909.

[7] Vaz-Pereira, Sara, Tiago Morais-Sarmento, and Raquel Esteves Marques. "Optical coherence tomography features of neovascularization in proliferative diabetic retinopathy: a systematic review." International journal of retina and vitreous 6.1 (2020): 26.


