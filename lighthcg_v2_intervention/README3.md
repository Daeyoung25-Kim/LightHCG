## LightHCG Causal Intervention Simulation for Glaucoma Treatment

#### <br> *Glaucoma Causal Intervention Simulation based on LightHCG version 2

<br> <div align="justify"> &emsp; Prior to reading this markdown file, please check the corresponding LightHCG_v2 README2.md file and python source codes for in-depth understanding of the overall causal intervention simulation process. (Base LightHCG model: (Version 2: 2026/10/31))
</div>

<br> <div align="justify"> &emsp; For practical implementations of LightHCG in visualizing glaucoma treatment simulations or glaucoma progression within the eye, a simplified causal intervention pipeline was designed and introduced as below. Though glaucoma is known to be irreversible in many cases, there are also cases where reversal of optic disc cupping is possible from Intra Ocular Pressure(IOP) alleviation due to (i) the specific status of progression (early stages) and (ii) ocular tissue elasticity from age or individual’s characteristics. If dysfunctional (*not in the stage of apoptosis), possibility of reversibility is valid regarding RGC axons within the glaucomatous eye. Considering the case where reversibility is guaranteed, it then becomes a crucial task to probe for effective treatments and estimate the degree(magnitude) of improvement from that specific treatment. Thus, this paper introduces an intervention(treatment/glaucoma progression) simulation algorithm to fulfill these tasks with causal validity and extreme convenience. Following the steps ([Step 1]~[Step 3]) annotated within the visual pipeline (below image), causal intervention effects from intervening Z<sub>2,0</sub>: neuroretinal rim damage (initial RGC axon damage) are computed and visualized from the fitted LightHCG_v2 framework.
</div>

<br> <div align="center">
<img width="1247" height="652" alt="image" src="https://github.com/user-attachments/assets/060580d7-69d7-44fc-a6ec-e905c9f7976e" />
</div>

<br> <div align="justify"> &emsp; Considering evaluations and validations carried out in [1], LightHCG framework not only returns valid latent causal representations(Z_2) of glaucoma factors such as neuroretinal rim thinning and optic cupping, but also extracts the underlying causal relationships between glaucomatous factors via a weighted latent causal adjacency matrix. This leads to the conclusion that causal effects deduced from altering individual ground truth glaucomatous factors can be approximated by results from intervening features within the Z2 space from LightHCG encoders under the assumption of J, Pearl’s Structural Causal Model(SCM)[2] and the Structural Causal Layer (intervention) approach from CausalVAE [3]. 
</div>

<br> <div align="justify"> &emsp; For glaucoma intervention simulations, fitted LightHCG(v2)’s Latent Graph Autoencoder structures and the Convolutional VAE Decoder part were utilized to construct the basis of the overall pipeline. Furthermore, to enhance significance of causal inference from fitted network structures, residual variable’s μ vector was approximated and added to the results of intervention (ẑ) as a means to achieve post-noise centering. As Graph Autoencoder-based causal learning approaches do not consider noise distributions in causality extractions, using residual values: (z-ẑ) to estimate bias terms and feature-wise noise distributions becomes essential for SCM assumptions to be sufficiently satisfied. (Post-noise centering for SCM assumption satisfaction. Mechanism explained in below equations).
</div>

$$
r= z-\hat{z} ; \quad r: \text{residual}, \quad r= \mu+\epsilon ; \quad E(\epsilon)=0, \epsilon: \text{noise variable}
$$

<sub> <div align="justify"> In LightHCG intervention simulations, bias terms: μ are approximated using the sample mean from residuals: r. Adding the approximated bias term: μ to ẑ, significance of intervention within causal latent space was enhanced, leading to better visual simulation results for practical implementations.
</div>

<br> <div align="center">
<img width="1237" height="522" alt="image" src="https://github.com/user-attachments/assets/b054afa8-e64e-4946-85c6-2619618555e9" />
</div>

<br> <div align ="justify"> &emsp; With post-noise centering and Graph Autoencoder-based causal intervention analysis both being completed, the resulting intervention latent vector from [STEP 1] is then used as input to the LightHCG decoder (fitted) to generate the visual status of retinal fundus after intervention [STEP 2]. Within the proposed causal intervention simulation pipeline, extracting the difference between two images: original reconstructed image and intervention based generated image, was implemented to emphasize the causal effect of intervention within the glaucomatous eye. As VAE structures are well known to have clear limitations in generating high quality images in terms of blurriness, generating intervention-based images from the LightHCG decoder itself was considered not to be sufficient to represent visual changes from causal treatments or disease progressions, which led to the use of absolute difference values generated from two images(original, intervened). First extracting absolute differences through color space conversion(RGB Channel to Grayscale) and quantile-based clipping, visual representations of representative absolute difference were then overlapped to the original retinal fundus image to emphasize specific regions where transformation is highly observed from intervention. Furthermore, contours and their boundaries existing within the visual absolute difference map were also extracted through Otsu’s method and OpenCV’s Retrieval Tree algorithm to enhance intuitive visual comprehension and explainability(Figure 1). For example, in Figure 1, results of intervening Z<sub>2,0</sub> from 0.1015 to 0.1000 were visualized based on the process explained as [STEP 3] in the proposed pipeline. Overlapping major absolute differences from intervention, researchers or clinicians can conclude that intervening Z<sub>2,0</sub> from 0.1015 to 0.1000 mainly affects the nasal/temporal/Inferior neuroretinal rim regions while partially affecting the optic cup region of a particular patient. Furthermore, by intervening on Z<sub>2,0</sub> with sequential values and continuously visualizing each resulting image as one frame, it becomes possible to trace the subsequent effects of causal intervention through GIF or MP4 files, leading to the possibility of simulating results from continuously intensifying treatment levels or longitudinal glaucoma progression. The overall process of the proposed pipeline can be summarized as TABLE I.
</div>

<br> <div align="center"><img width="602" height="681" alt="image" src="https://github.com/user-attachments/assets/34c48a27-6b0a-4543-86cb-dfe909a1cbc9" />
</div>

#### <br> *Causal Intervention Simulation Examples

<br> <div align="justify"> &emsp; For further explanation, two causal glaucoma intervention simulations were executed as Figure 2 (*based on type1 MP4 file) and Figure 3 (*based on the type2 MP4 file). Figure 2 represents a case where application of treatment is assumed for glaucoma alleviation [Simulation 1], whereas Figure 3 represents a case where rapid glaucoma progression is assumed within a normal eye without specific treatments. ([Simulation 1]: type1 MP4 file, Figure 2, [Simulation 2]: type2 MP4 file, Figure 3). In [Simulation 1], it is shown that the proposed causal intervention framework can enable treatment scheduling and treatment level optimization by returning intervention-wise visual glaucoma alleviation results. For example in [Simulation 1], as Z<sub>2,0</sub> is decreased from 0.1015 to 0.0853, regions within the glaucomatous eye were found to be improved in the following order: inferior/nasal/temporal neuroretinal rim regions → superior/nasal/temporal neuroretinal rim → optic cup. This implies that through low level treatments, such as slightly lowering IOP within the eye, nasal/inferior/temporal neuroretinal rim damage is mostly likely to be alleviated when reversibility is assumed, whereas through strong level interventions, not only the neuroretinal rim but also optic cup regions are expected to be mainly alleviated within the glaucomatous eye, which can lead to significant restorations of the patient’s visual field. Using this simulation result, one can find the optimal level of treatment to alleviate retinal cell damage in pre-targeted regions, leading to the possibility of valid personalized glaucoma treatments for practical vision retrieval.
</div>

<br><table width="100%">
  <tr>
    <td width=40% align="center">
      <img width="300" height="300" alt="image" src="https://github.com/user-attachments/assets/27ed869f-21cc-46cf-8f5b-063ff6535ad3" />
    </td>
    <td width="40%" align="center">
      <video src="https://github.com/user-attachments/assets/a44caed8-f3f3-4b1c-b640-c9082ed325c1" width="300px" autoplay loop muted playsinline controls></video>
    </td>
  </tr>
</table>

##### *With Intervention-based Contours
<table width="100%">
  <tr>
    <td width=40% align="center">
      <img width="300" height="300" alt="image" src="https://github.com/user-attachments/assets/27ed869f-21cc-46cf-8f5b-063ff6535ad3" />
    </td>
    <td width="40%" align="center">
      <video src="https://github.com/user-attachments/assets/d7685720-d590-4377-8278-27866ea7c8c8" width="100px" autoplay loop muted playsinline controls></video>
    </td>
  </tr>
</table>

##### *Without Intervention-based Contours

<br><div align="center"> <img width="1262" height="582" alt="image" src="https://github.com/user-attachments/assets/d93fb075-4c00-49ab-8bc9-aac74f16946b" />
</div>

<br><div align="justify"> &emsp; Meanwhile, in [Simulation 2], it is shown that the proposed framework can enable both glaucoma progression tracing and identifying relatively vulnerable regions within the optic disc when glaucoma becomes present in a non-glaucomatous eye. For example in [Simulation 2], as Z<sub>2,0</sub> is increased from 0.0819 to 0.1076, both the neuroretinal rim and optic cup regions were found to be significantly damaged due to glaucoma progression. Specifically, while both neuroretinal rim and optic cup regions were found to be hindered in the early stages of Z<sub>2,0</sub> intervention (increase), after Z<sub>2,0</sub> reaches 0.0847, optic cup regions were mostly found to be affected, rather than the neuroretinal rim (*representation of moderate ~ severe stages of glaucoma). Thus, through [Simulation 2], one can conclude that benefits of causal intervention to slow down glaucoma progression would have significant gaps based on whether the patient’s neuroretinal rim status(Z<sub>2,0</sub>) has exceeded 0.0847, leading to optimal proactive intervention points for higher vision preservation.
</div>

<br><table width="100%">
  <tr>
    <td width=40% align="center">
      <img width="300" height="300" alt="image" src="https://github.com/user-attachments/assets/277715c1-bea3-44fd-a0a1-1b93158c05e6" />
    </td>
    <td width="40%" align="center">
      <video src="https://github.com/user-attachments/assets/1fdd606f-85c2-4153-965f-6fd2b36a11f8" width="300px" autoplay loop muted playsinline controls></video>
    </td>
  </tr>
</table>

##### *With Intervention-based Contours
<table width="100%">
  <tr>
    <td width=40% align="center">
      <img width="300" height="300" alt="image" src="https://github.com/user-attachments/assets/277715c1-bea3-44fd-a0a1-1b93158c05e6" />
    </td>
    <td width="40%" align="center">
      <video src="https://github.com/user-attachments/assets/7882254c-a4ce-4850-9ba7-4538879efdd5" width="100px" autoplay loop muted playsinline controls></video>
    </td>
  </tr>
</table>

##### *Without Intervention-based Contours

<br><div align="center"><img width="1257" height="557" alt="image" src="https://github.com/user-attachments/assets/35a4470c-8af0-48e8-b480-b7583cee2bf6" />
</div>

<br><div align="justify"> &emsp; As exhibited in MP4 simulation results, not only latent causal(physical) factors of glaucoma can be extracted for causal lightweight downstream glaucoma classification, but also valid visual glaucoma intervention (treatment/progression) analysis under causal simulations can be achieved through the proposed LightHCG framework. While being free from spurious correlations by incorporating latent causal representation learning to conventional vision model architectures, LightHCG expands its field from reliable causal vision detection tasks to visualizing glaucoma treatment trajectories or glaucoma progression estimation.
</div>

<br><div align="justify">**Remaining Limitations**: In LightHCG, insufficiency regarding causal identification of neovascularization within glaucoma is still present, which can be attributed to the use of extremely lightweight CNN structures or VAE reconstruction objectives. To guarantee strong success in real world ophthalmology applications, additional methods (such as vessel segmentation or advanced CNN structures for abnormal vessel detection) to identify glaucoma-related neovascularization from retinal images or incorporating OCTA data are recommended in follow-up studies.
</div>

<br><div align="justify"> For more information regarding specific LightHCG structures or experimental results, please check the original article and LightHCG_v2 markdown files.

Original paper: https://arxiv.org/abs/2512.02437

LightHCG_v2: https://github.com/Daeyoung25-Kim/LightHCG/blob/main/lighthcg_v2/README2.md
</div>

<br><div align="justify"> **If you find LightHCG helpful, please cite the original article: https://arxiv.org/pdf/2512.02437**

- D, Kim, “LightHCG: a Lightweight yet powerful HSIC Disentanglement based Causal Glaucoma Detection Model framework”, arXiv:2512.02437, pp. 1-11, 2025.
</div>

<br><div align="justify"> **Thank you!**
</div>


<br> **Reference**

[1] D, Kim, “LightHCG: a Lightweight yet powerful HSIC Disentanglement based Causal Glaucoma Detection Model framework”, arXiv:2512.02437, pp. 1-11, 2025.

[2] J, Pearl, Causality, Cambridge university press, 2009.

[3] M, Yang et al., "CausalVAE: Disentangled Representation Learning via Neural Structural Causal Models", CVPR 2021, pp. 9593-9602, 2021.
