# Test Queries Used in the Retrieval Evaluation

Source: `medquad_test_holdout.jsonl` (500 MedQuAD questions held out of the corpus build, so no query text appears in any indexed chunk).

Relevance was judged model-independently: a chunk is relevant if it mentions the query's condition entity (word-boundary on normalized title+text), with aliases expanded from MedQuAD naming conventions. Queries with no extractable entity (28) were skipped.

- Total holdout questions: 500
- Queries actually used (entity extracted): 472
- Skipped (no entity): 28

Each query is evaluated inside every corpus stratum where at least one chunk mentions the entity, producing 874 query-domain pairs (A PubMed 139, B Clinical Guidelines 172, C Medical Textbooks 134, D NIH Health Information 358, E PubMed Pharmacology 71).

## Used queries

Question types: cause (24), complications (1), diagnosis (33), frequency (31), genetic (31), info (121), inheritance (51), prognosis (11), stages (4), susceptibility (12), symptom (83), treatment (70).

### cause

1. `medquad_1454` — What causes What I need to know about Erectile Dysfunction ?
   - aliases: what i need to know about erectile dysfunction
2. `medquad_1832` — What causes Urine Blockage in Newborns ?
   - aliases: urine blockage in newborns
3. `medquad_2040` — What causes Primary Hyperparathyroidism ?
   - aliases: primary hyperparathyroidism
4. `medquad_2226` — What causes Causes of Diabetes ?
   - aliases: causes of diabetes
5. `medquad_2245` — What causes Diarrhea ?
   - aliases: diarrhea
6. `medquad_2274` — What causes Primary Sclerosing Cholangitis ?
   - aliases: primary sclerosing cholangitis
7. `medquad_2321` — What causes What I need to know about Gas ?
   - aliases: what i need to know about gas
8. `medquad_2386` — What causes IgA Nephropathy ?
   - aliases: iga nephropathy
9. `medquad_3507` — What causes Diabetic Retinopathy ?
   - aliases: diabetic retinopathy
10. `medquad_4120` — What causes Asbestos-Related Lung Diseases ?
   - aliases: asbestos related lung diseases
11. `medquad_4286` — What causes Pneumonia ?
   - aliases: pneumonia
12. `medquad_4572` — What causes Antiphospholipid Antibody Syndrome ?
   - aliases: antiphospholipid antibody syndrome
13. `medquad_11146` — What causes Myotonic dystrophy ?
   - aliases: myotonic dystrophy
14. `medquad_11436` — What causes Cold urticaria ?
   - aliases: cold urticaria
15. `medquad_12108` — What causes Friedreich ataxia ?
   - aliases: friedreich ataxia
16. `medquad_12622` — What causes Meesmann corneal dystrophy ?
   - aliases: meesmann corneal dystrophy
17. `medquad_12762` — What causes Hypomyelination with atrophy of basal ganglia and cerebellum ?
   - aliases: hypomyelination with atrophy of basal ganglia and cerebellum
18. `medquad_13580` — What causes Erythropoietic protoporphyria ?
   - aliases: erythropoietic protoporphyria
19. `medquad_14246` — What causes Hallermann-Streiff syndrome ?
   - aliases: hallermann streiff syndrome
20. `medquad_14299` — What causes Sialadenitis ?
   - aliases: sialadenitis
21. `medquad_14476` — What causes Multiple myeloma ?
   - aliases: multiple myeloma
22. `medquad_14747` — What causes Subacute cerebellar degeneration ?
   - aliases: subacute cerebellar degeneration
23. `medquad_15035` — What causes Ollier disease ?
   - aliases: ollier disease
24. `medquad_15998` — What causes Microhydranencephaly ?
   - aliases: microhydranencephaly

### complications

25. `medquad_1423` — What are the complications of Lupus Nephritis ?
   - aliases: lupus nephritis

### diagnosis

26. `medquad_13` — How to diagnose Parasites - Trichuriasis (also known as Whipworm Infection) ?
   - aliases: parasites trichuriasis also known as whipworm infection,  whipworm infection, whipworm infection, parasites trichuriasis, trichuriasis
27. `medquad_212` — How to diagnose Crimean-Congo Hemorrhagic Fever (CCHF) ?
   - aliases: crimean congo hemorrhagic fever cchf, cchf, crimean congo hemorrhagic fever
28. `medquad_1370` — How to diagnose What I need to know about Crohn's Disease ?
   - aliases: what i need to know about crohn s disease
29. `medquad_1501` — How to diagnose Hypothyroidism ?
   - aliases: hypothyroidism
30. `medquad_1664` — How to diagnose What I need to know about Hirschsprung Disease ?
   - aliases: what i need to know about hirschsprung disease
31. `medquad_1775` — How to diagnose Kidney Disease of Diabetes ?
   - aliases: kidney disease of diabetes
32. `medquad_1863` — How to diagnose Gastroparesis ?
   - aliases: gastroparesis
33. `medquad_2104` — How to diagnose Overview of Kidney Disease in Children ?
   - aliases: overview of kidney disease in children
34. `medquad_2465` — How to diagnose Medullary Sponge Kidney ?
   - aliases: medullary sponge kidney
35. `medquad_2686` — How to diagnose Laryngeal Cancer ?
   - aliases: laryngeal cancer
36. `medquad_2778` — How to diagnose Ewing Sarcoma ?
   - aliases: ewing sarcoma
37. `medquad_3056` — How to diagnose Childhood Brain and Spinal Cord Tumors ?
   - aliases: childhood brain and spinal cord tumors
38. `medquad_3208` — How to diagnose Adult Hodgkin Lymphoma ?
   - aliases: adult hodgkin lymphoma
39. `medquad_3224` — How to diagnose Intraocular (Uveal) Melanoma ?
   - aliases: intraocular uveal melanoma, uveal, intraocular melanoma
40. `medquad_3779` — How to diagnose Psoriasis ?
   - aliases: psoriasis
41. `medquad_4170` — How to diagnose Cystic Fibrosis ?
   - aliases: cystic fibrosis
42. `medquad_4176` — How to diagnose Peripheral Artery Disease ?
   - aliases: peripheral artery disease
43. `medquad_4340` — How to diagnose Hypersensitivity Pneumonitis ?
   - aliases: hypersensitivity pneumonitis
44. `medquad_4534` — How to diagnose Deep Vein Thrombosis ?
   - aliases: deep vein thrombosis
45. `medquad_4575` — How to diagnose Antiphospholipid Antibody Syndrome ?
   - aliases: antiphospholipid antibody syndrome
46. `medquad_11078` — How to diagnose Bilateral perisylvian polymicrogyria ?
   - aliases: bilateral perisylvian polymicrogyria
47. `medquad_11270` — How to diagnose 11-beta-hydroxylase deficiency ?
   - aliases: 11 beta hydroxylase deficiency
48. `medquad_12252` — How to diagnose Holt-Oram syndrome ?
   - aliases: holt oram syndrome
49. `medquad_12455` — How to diagnose Multiple sclerosis ?
   - aliases: multiple sclerosis
50. `medquad_12582` — How to diagnose Mosaic trisomy 9 ?
   - aliases: mosaic trisomy 9
51. `medquad_13510` — How to diagnose Buschke Ollendorff syndrome ?
   - aliases: buschke ollendorff syndrome
52. `medquad_14014` — How to diagnose Laron syndrome ?
   - aliases: laron syndrome
53. `medquad_14086` — How to diagnose Madelung disease ?
   - aliases: madelung disease
54. `medquad_14124` — How to diagnose Congenital sucrase-isomaltase deficiency ?
   - aliases: congenital sucrase isomaltase deficiency
55. `medquad_15128` — How to diagnose Cohen syndrome ?
   - aliases: cohen syndrome
56. `medquad_15303` — How to diagnose Weill-Marchesani syndrome ?
   - aliases: weill marchesani syndrome
57. `medquad_15315` — How to diagnose Parkinson disease ?
   - aliases: parkinson disease
58. `medquad_15924` — How to diagnose Situs inversus ?
   - aliases: situs inversus

### frequency

59. `medquad_2081` — How many people are affected by Prolactinoma ?
   - aliases: prolactinoma
60. `medquad_5854` — How many people are affected by RAPADILINO syndrome ?
   - aliases: rapadilino syndrome
61. `medquad_5954` — How many people are affected by autosomal dominant vitreoretinochoroidopathy ?
   - aliases: autosomal dominant vitreoretinochoroidopathy
62. `medquad_6089` — How many people are affected by hereditary diffuse gastric cancer ?
   - aliases: hereditary diffuse gastric cancer
63. `medquad_6239` — How many people are affected by Czech dysplasia ?
   - aliases: czech dysplasia
64. `medquad_6539` — How many people are affected by trisomy 13 ?
   - aliases: trisomy 13
65. `medquad_6984` — How many people are affected by X-linked adrenal hypoplasia congenita ?
   - aliases: x linked adrenal hypoplasia congenita
66. `medquad_7004` — How many people are affected by sialic acid storage disease ?
   - aliases: sialic acid storage disease
67. `medquad_7164` — How many people are affected by congenital hypothyroidism ?
   - aliases: congenital hypothyroidism
68. `medquad_7304` — How many people are affected by hypochondroplasia ?
   - aliases: hypochondroplasia
69. `medquad_7314` — How many people are affected by cleidocranial dysplasia ?
   - aliases: cleidocranial dysplasia
70. `medquad_7839` — How many people are affected by hereditary angioedema ?
   - aliases: hereditary angioedema
71. `medquad_7994` — How many people are affected by X-linked chondrodysplasia punctata 2 ?
   - aliases: x linked chondrodysplasia punctata 2
72. `medquad_8004` — How many people are affected by familial atrial fibrillation ?
   - aliases: familial atrial fibrillation
73. `medquad_8024` — How many people are affected by hand-foot-genital syndrome ?
   - aliases: hand foot genital syndrome
74. `medquad_8524` — How many people are affected by Laron syndrome ?
   - aliases: laron syndrome
75. `medquad_8544` — How many people are affected by autosomal recessive hyper-IgE syndrome ?
   - aliases: autosomal recessive hyper ige syndrome
76. `medquad_8559` — How many people are affected by idiopathic inflammatory myopathy ?
   - aliases: idiopathic inflammatory myopathy
77. `medquad_8609` — How many people are affected by ethylmalonic encephalopathy ?
   - aliases: ethylmalonic encephalopathy
78. `medquad_8679` — How many people are affected by osteoglophonic dysplasia ?
   - aliases: osteoglophonic dysplasia
79. `medquad_8924` — How many people are affected by lattice corneal dystrophy type II ?
   - aliases: lattice corneal dystrophy type ii
80. `medquad_9129` — How many people are affected by glutathione synthetase deficiency ?
   - aliases: glutathione synthetase deficiency
81. `medquad_9299` — How many people are affected by congenital diaphragmatic hernia ?
   - aliases: congenital diaphragmatic hernia
82. `medquad_9779` — How many people are affected by Buschke-Ollendorff syndrome ?
   - aliases: buschke ollendorff syndrome
83. `medquad_9784` — How many people are affected by granulomatosis with polyangiitis ?
   - aliases: granulomatosis with polyangiitis
84. `medquad_10134` — How many people are affected by progressive external ophthalmoplegia ?
   - aliases: progressive external ophthalmoplegia
85. `medquad_10214` — How many people are affected by Canavan disease ?
   - aliases: canavan disease
86. `medquad_10559` — How many people are affected by Coffin-Siris syndrome ?
   - aliases: coffin siris syndrome
87. `medquad_10819` — How many people are affected by neuropathy, ataxia, and retinitis pigmentosa ?
   - aliases: neuropathy ataxia and retinitis pigmentosa
88. `medquad_10929` — How many people are affected by complement factor I deficiency ?
   - aliases: complement factor i deficiency
89. `medquad_11014` — How many people are affected by Lowe syndrome ?
   - aliases: lowe syndrome

### genetic

90. `medquad_6300` — What are the genetic changes related to LAMA2-related muscular dystrophy ?
   - aliases: lama2 related muscular dystrophy
91. `medquad_6515` — What are the genetic changes related to CHOPS syndrome ?
   - aliases: chops syndrome
92. `medquad_6525` — What are the genetic changes related to Kabuki syndrome ?
   - aliases: kabuki syndrome
93. `medquad_6865` — What are the genetic changes related to Carpenter syndrome ?
   - aliases: carpenter syndrome
94. `medquad_6940` — What are the genetic changes related to propionic acidemia ?
   - aliases: propionic acidemia
95. `medquad_7010` — What are the genetic changes related to familial dilated cardiomyopathy ?
   - aliases: familial dilated cardiomyopathy
96. `medquad_7020` — What are the genetic changes related to oral-facial-digital syndrome ?
   - aliases: oral facial digital syndrome
97. `medquad_7055` — What are the genetic changes related to pulmonary arterial hypertension ?
   - aliases: pulmonary arterial hypertension
98. `medquad_7170` — What are the genetic changes related to Rubinstein-Taybi syndrome ?
   - aliases: rubinstein taybi syndrome
99. `medquad_7190` — What are the genetic changes related to Manitoba oculotrichoanal syndrome ?
   - aliases: manitoba oculotrichoanal syndrome
100. `medquad_7505` — What are the genetic changes related to Duane-radial ray syndrome ?
   - aliases: duane radial ray syndrome
101. `medquad_7540` — What are the genetic changes related to boomerang dysplasia ?
   - aliases: boomerang dysplasia
102. `medquad_7745` — What are the genetic changes related to adenylosuccinate lyase deficiency ?
   - aliases: adenylosuccinate lyase deficiency
103. `medquad_8165` — What are the genetic changes related to dihydropyrimidinase deficiency ?
   - aliases: dihydropyrimidinase deficiency
104. `medquad_8185` — What are the genetic changes related to nonsyndromic aplasia cutis congenita ?
   - aliases: nonsyndromic aplasia cutis congenita
105. `medquad_8630` — What are the genetic changes related to guanidinoacetate methyltransferase deficiency ?
   - aliases: guanidinoacetate methyltransferase deficiency
106. `medquad_8650` — What are the genetic changes related to hereditary hypophosphatemic rickets ?
   - aliases: hereditary hypophosphatemic rickets
107. `medquad_8685` — What are the genetic changes related to Schimke immuno-osseous dysplasia ?
   - aliases: schimke immuno osseous dysplasia
108. `medquad_8690` — What are the genetic changes related to oculocutaneous albinism ?
   - aliases: oculocutaneous albinism
109. `medquad_8845` — What are the genetic changes related to Peters plus syndrome ?
   - aliases: peters plus syndrome
110. `medquad_9105` — What are the genetic changes related to epidermolytic hyperkeratosis ?
   - aliases: epidermolytic hyperkeratosis
111. `medquad_9115` — What are the genetic changes related to fucosidosis ?
   - aliases: fucosidosis
112. `medquad_9125` — What are the genetic changes related to centronuclear myopathy ?
   - aliases: centronuclear myopathy
113. `medquad_9810` — What are the genetic changes related to polycystic lipomembranous osteodysplasia with sclerosing leukoencephalopathy ?
   - aliases: polycystic lipomembranous osteodysplasia with sclerosing leukoencephalopathy
114. `medquad_9830` — What are the genetic changes related to familial isolated pituitary adenoma ?
   - aliases: familial isolated pituitary adenoma
115. `medquad_9840` — What are the genetic changes related to holocarboxylase synthetase deficiency ?
   - aliases: holocarboxylase synthetase deficiency
116. `medquad_10000` — What are the genetic changes related to inherited thyroxine-binding globulin deficiency ?
   - aliases: inherited thyroxine binding globulin deficiency
117. `medquad_10295` — What are the genetic changes related to Donnai-Barrow syndrome ?
   - aliases: donnai barrow syndrome
118. `medquad_10360` — What are the genetic changes related to spina bifida ?
   - aliases: spina bifida
119. `medquad_10885` — What are the genetic changes related to myotonia congenita ?
   - aliases: myotonia congenita
120. `medquad_11005` — What are the genetic changes related to achondroplasia ?
   - aliases: achondroplasia

### info

121. `medquad_638` — What is (are) Melkersson-Rosenthal Syndrome ?
   - aliases: are melkersson rosenthal syndrome, melkersson rosenthal syndrome
122. `medquad_1302` — What is (are) Attention Deficit-Hyperactivity Disorder ?
   - aliases: are attention deficit hyperactivity disorder, attention deficit hyperactivity disorder
123. `medquad_1444` — What is (are) Hematuria (Blood in the Urine) ?
   - aliases: are hematuria blood in the urine, blood in the urine, hematuria
124. `medquad_1647` — What is (are) What I need to know about Diverticular Disease ?
   - aliases: are what i need to know about diverticular disease, what i need to know about diverticular disease
125. `medquad_1916` — What is (are) Financial Help for Diabetes Care ?
   - aliases: are financial help for diabetes care, financial help for diabetes care
126. `medquad_1921` — What is (are) Viral Hepatitis: A through E and Beyond ?
   - aliases: are viral hepatitis a through e and beyond, viral hepatitis a through e and beyond
127. `medquad_1929` — What is (are) Diabetic Neuropathies: The Nerve Damage of Diabetes ?
   - aliases: are diabetic neuropathies the nerve damage of diabetes, diabetic neuropathies the nerve damage of diabetes
128. `medquad_2098` — What is (are) Solitary Kidney ?
   - aliases: are solitary kidney, solitary kidney
129. `medquad_2254` — What is (are) Biliary Atresia ?
   - aliases: are biliary atresia, biliary atresia
130. `medquad_2292` — What is (are) Kidney Failure: Eat Right to Feel Right on Hemodialysis ?
   - aliases: are kidney failure eat right to feel right on hemodialysis, kidney failure eat right to feel right on hemodialysis
131. `medquad_2339` — What is (are) Mineral and Bone Disorder in Chronic Kidney Disease ?
   - aliases: are mineral and bone disorder in chronic kidney disease, mineral and bone disorder in chronic kidney disease
132. `medquad_2538` — What is (are) What I need to know about Gestational Diabetes ?
   - aliases: are what i need to know about gestational diabetes, what i need to know about gestational diabetes
133. `medquad_2582` — What is (are) Neuroblastoma ?
   - aliases: are neuroblastoma, neuroblastoma
134. `medquad_2625` — What is (are) Childhood Acute Lymphoblastic Leukemia ?
   - aliases: are childhood acute lymphoblastic leukemia, childhood acute lymphoblastic leukemia
135. `medquad_2640` — What is (are) Myelodysplastic/ Myeloproliferative Neoplasms ?
   - aliases: are myelodysplastic myeloproliferative neoplasms, myelodysplastic myeloproliferative neoplasms
136. `medquad_3060` — What is (are) Endometrial Cancer ?
   - aliases: are endometrial cancer, endometrial cancer
137. `medquad_3070` — What is (are) Mycosis Fungoides and the Szary Syndrome ?
   - aliases: are mycosis fungoides and the szary syndrome, mycosis fungoides and the szary syndrome
138. `medquad_3349` — What is (are) High Blood Cholesterol ?
   - aliases: are high blood cholesterol, high blood cholesterol
139. `medquad_3358` — What is (are) High Blood Cholesterol ?
   - aliases: are high blood cholesterol, high blood cholesterol
140. `medquad_3394` — What is (are) Age-related Macular Degeneration ?
   - aliases: are age related macular degeneration, age related macular degeneration
141. `medquad_3492` — What is (are) Peripheral Arterial Disease (P.A.D.) ?
   - aliases: are peripheral arterial disease p a d, p a d, peripheral arterial disease
142. `medquad_3580` — What is (are) Dry Mouth ?
   - aliases: are dry mouth, dry mouth
143. `medquad_3665` — What is (are) Problems with Taste ?
   - aliases: are problems with taste, problems with taste
144. `medquad_3965` — What is (are) Alzheimer's Caregiving ?
   - aliases: are alzheimer s caregiving, alzheimer s caregiving
145. `medquad_4681` — What is (are) Chronic Myeloid Leukemia ?
   - aliases: are chronic myeloid leukemia, chronic myeloid leukemia
146. `medquad_4828` — What is (are) Breast Cancer ?
   - aliases: are breast cancer, breast cancer
147. `medquad_4835` — What is (are) Acute Bronchitis ?
   - aliases: are acute bronchitis, acute bronchitis
148. `medquad_4852` — What is (are) Earthquakes ?
   - aliases: are earthquakes, earthquakes
149. `medquad_5008` — What is (are) Hemochromatosis ?
   - aliases: are hemochromatosis, hemochromatosis
150. `medquad_5064` — What is (are) Attention Deficit Hyperactivity Disorder ?
   - aliases: are attention deficit hyperactivity disorder, attention deficit hyperactivity disorder
151. `medquad_5072` — What is (are) Infections and Pregnancy ?
   - aliases: are infections and pregnancy, infections and pregnancy
152. `medquad_5093` — What is (are) Migraine ?
   - aliases: are migraine, migraine
153. `medquad_5158` — What is (are) Pulmonary Fibrosis ?
   - aliases: are pulmonary fibrosis, pulmonary fibrosis
154. `medquad_5169` — What is (are) Facial Injuries and Disorders ?
   - aliases: are facial injuries and disorders, facial injuries and disorders
155. `medquad_5182` — What is (are) Brain Tumors ?
   - aliases: are brain tumors, brain tumors
156. `medquad_5215` — What is (are) Hay Fever ?
   - aliases: are hay fever, hay fever
157. `medquad_5231` — What is (are) Enlarged Prostate (BPH) ?
   - aliases: are enlarged prostate bph, enlarged prostate
158. `medquad_5242` — What is (are) Gay, Lesbian, Bisexual and Transgender Health ?
   - aliases: are gay lesbian bisexual and transgender health, gay lesbian bisexual and transgender health
159. `medquad_5293` — What is (are) Salmonella Infections ?
   - aliases: are salmonella infections, salmonella infections
160. `medquad_5324` — What is (are) Atrial Fibrillation ?
   - aliases: are atrial fibrillation, atrial fibrillation
161. `medquad_5329` — What is (are) Peripheral Nerve Disorders ?
   - aliases: are peripheral nerve disorders, peripheral nerve disorders
162. `medquad_5394` — What is (are) Fistulas ?
   - aliases: are fistulas, fistulas
163. `medquad_5408` — What is (are) Breast Diseases ?
   - aliases: are breast diseases, breast diseases
164. `medquad_5449` — What is (are) Melanoma ?
   - aliases: are melanoma, melanoma
165. `medquad_5560` — What is (are) Pancreatic Diseases ?
   - aliases: are pancreatic diseases, pancreatic diseases
166. `medquad_5763` — What is (are) Jervell and Lange-Nielsen syndrome ?
   - aliases: are jervell and lange nielsen syndrome, jervell and lange nielsen syndrome
167. `medquad_6228` — What is (are) otospondylomegaepiphyseal dysplasia ?
   - aliases: are otospondylomegaepiphyseal dysplasia, otospondylomegaepiphyseal dysplasia
168. `medquad_6278` — What is (are) MECP2 duplication syndrome ?
   - aliases: are mecp2 duplication syndrome, mecp2 duplication syndrome
169. `medquad_6328` — What is (are) Barth syndrome ?
   - aliases: are barth syndrome, barth syndrome
170. `medquad_6693` — What is (are) pantothenate kinase-associated neurodegeneration ?
   - aliases: are pantothenate kinase associated neurodegeneration, pantothenate kinase associated neurodegeneration
171. `medquad_6883` — What is (are) cerebral autosomal recessive arteriopathy with subcortical infarcts and leukoencephalopathy ?
   - aliases: are cerebral autosomal recessive arteriopathy with subcortical infarcts and leukoencephalopathy, cerebral autosomal recessive arteriopathy with subcortical infarcts and leukoencephalopathy
172. `medquad_6913` — What is (are) Ohdo syndrome, Maat-Kievit-Brunner type ?
   - aliases: are ohdo syndrome maat kievit brunner type, ohdo syndrome maat kievit brunner type
173. `medquad_7133` — What is (are) mitochondrial complex III deficiency ?
   - aliases: are mitochondrial complex iii deficiency, mitochondrial complex iii deficiency
174. `medquad_7223` — What is (are) branchio-oculo-facial syndrome ?
   - aliases: are branchio oculo facial syndrome, branchio oculo facial syndrome
175. `medquad_7288` — What is (are) metachromatic leukodystrophy ?
   - aliases: are metachromatic leukodystrophy, metachromatic leukodystrophy
176. `medquad_7623` — What is (are) combined malonic and methylmalonic aciduria ?
   - aliases: are combined malonic and methylmalonic aciduria, combined malonic and methylmalonic aciduria
177. `medquad_7628` — What is (are) hereditary fructose intolerance ?
   - aliases: are hereditary fructose intolerance, hereditary fructose intolerance
178. `medquad_7683` — What is (are) Bowen-Conradi syndrome ?
   - aliases: are bowen conradi syndrome, bowen conradi syndrome
179. `medquad_7798` — What is (are) alternating hemiplegia of childhood ?
   - aliases: are alternating hemiplegia of childhood, alternating hemiplegia of childhood
180. `medquad_8023` — What is (are) hand-foot-genital syndrome ?
   - aliases: are hand foot genital syndrome, hand foot genital syndrome
181. `medquad_8123` — What is (are) neurofibromatosis type 1 ?
   - aliases: are neurofibromatosis type 1, neurofibromatosis type 1
182. `medquad_8228` — What is (are) North American Indian childhood cirrhosis ?
   - aliases: are north american indian childhood cirrhosis, north american indian childhood cirrhosis
183. `medquad_8238` — What is (are) cryptogenic cirrhosis ?
   - aliases: are cryptogenic cirrhosis, cryptogenic cirrhosis
184. `medquad_8493` — What is (are) Friedreich ataxia ?
   - aliases: are friedreich ataxia, friedreich ataxia
185. `medquad_8583` — What is (are) dyserythropoietic anemia and thrombocytopenia ?
   - aliases: are dyserythropoietic anemia and thrombocytopenia, dyserythropoietic anemia and thrombocytopenia
186. `medquad_8698` — What is (are) ovarian cancer ?
   - aliases: are ovarian cancer, ovarian cancer
187. `medquad_8703` — What is (are) multiple lentigines syndrome ?
   - aliases: are multiple lentigines syndrome, multiple lentigines syndrome
188. `medquad_8743` — What is (are) Mowat-Wilson syndrome ?
   - aliases: are mowat wilson syndrome, mowat wilson syndrome
189. `medquad_8748` — What is (are) intranuclear rod myopathy ?
   - aliases: are intranuclear rod myopathy, intranuclear rod myopathy
190. `medquad_8773` — What is (are) Meckel syndrome ?
   - aliases: are meckel syndrome, meckel syndrome
191. `medquad_8903` — What is (are) recurrent hydatidiform mole ?
   - aliases: are recurrent hydatidiform mole, recurrent hydatidiform mole
192. `medquad_8943` — What is (are) leukoencephalopathy with vanishing white matter ?
   - aliases: are leukoencephalopathy with vanishing white matter, leukoencephalopathy with vanishing white matter
193. `medquad_8998` — What is (are) geleophysic dysplasia ?
   - aliases: are geleophysic dysplasia, geleophysic dysplasia
194. `medquad_9108` — What is (are) progressive familial heart block ?
   - aliases: are progressive familial heart block, progressive familial heart block
195. `medquad_9338` — What is (are) cranioectodermal dysplasia ?
   - aliases: are cranioectodermal dysplasia, cranioectodermal dysplasia
196. `medquad_9688` — What is (are) 3-hydroxyacyl-CoA dehydrogenase deficiency ?
   - aliases: are 3 hydroxyacyl coa dehydrogenase deficiency, 3 hydroxyacyl coa dehydrogenase deficiency
197. `medquad_10278` — What is (are) pseudohypoaldosteronism type 2 ?
   - aliases: are pseudohypoaldosteronism type 2, pseudohypoaldosteronism type 2
198. `medquad_10688` — What is (are) neuromyelitis optica ?
   - aliases: are neuromyelitis optica, neuromyelitis optica
199. `medquad_10983` — What is (are) Laing distal myopathy ?
   - aliases: are laing distal myopathy, laing distal myopathy
200. `medquad_11457` — What is (are) Acromegaly ?
   - aliases: are acromegaly, acromegaly
201. `medquad_11724` — What is (are) Barber Say syndrome ?
   - aliases: are barber say syndrome, barber say syndrome
202. `medquad_11850` — What is (are) DICER1-related pleuropulmonary blastoma cancer predisposition syndrome ?
   - aliases: are dicer1 related pleuropulmonary blastoma cancer predisposition syndrome, dicer1 related pleuropulmonary blastoma cancer predisposition syndrome
203. `medquad_11934` — What is (are) Prolactinoma, familial ?
   - aliases: are prolactinoma familial, prolactinoma familial
204. `medquad_11948` — What is (are) Lafora disease ?
   - aliases: are lafora disease, lafora disease
205. `medquad_11954` — What is (are) Granulomatous Amebic Encephalitis ?
   - aliases: are granulomatous amebic encephalitis, granulomatous amebic encephalitis
206. `medquad_12403` — What is (are) Hairy tongue ?
   - aliases: are hairy tongue, hairy tongue
207. `medquad_12535` — What is (are) Childhood hypophosphatasia ?
   - aliases: are childhood hypophosphatasia, childhood hypophosphatasia
208. `medquad_12964` — What is (are) Paraneoplastic cerebellar degeneration ?
   - aliases: are paraneoplastic cerebellar degeneration, paraneoplastic cerebellar degeneration
209. `medquad_13056` — What is (are) Kaposi sarcoma ?
   - aliases: are kaposi sarcoma, kaposi sarcoma
210. `medquad_13087` — What is (are) 17q23.1q23.2 microdeletion syndrome ?
   - aliases: are 17q23 1q23 2 microdeletion syndrome, 17q23 1q23 2 microdeletion syndrome
211. `medquad_13096` — What is (are) Hydrops fetalis ?
   - aliases: are hydrops fetalis, hydrops fetalis
212. `medquad_13185` — What is (are) X-linked visceral heterotaxy 1 ?
   - aliases: are x linked visceral heterotaxy 1, x linked visceral heterotaxy 1
213. `medquad_13248` — What is (are) Progeria ?
   - aliases: are progeria, progeria
214. `medquad_13306` — What is (are) Pseudohypoparathyroidism ?
   - aliases: are pseudohypoparathyroidism, pseudohypoparathyroidism
215. `medquad_13356` — What is (are) COACH syndrome ?
   - aliases: are coach syndrome, coach syndrome
216. `medquad_13382` — What is (are) Peutz-Jeghers syndrome ?
   - aliases: are peutz jeghers syndrome, peutz jeghers syndrome
217. `medquad_13737` — What is (are) Anophthalmia plus syndrome ?
   - aliases: are anophthalmia plus syndrome, anophthalmia plus syndrome
218. `medquad_13824` — What is (are) Urachal cyst ?
   - aliases: are urachal cyst, urachal cyst
219. `medquad_13848` — What is (are) Factor V deficiency ?
   - aliases: are factor v deficiency, factor v deficiency
220. `medquad_13861` — What is (are) Autosomal dominant nocturnal frontal lobe epilepsy ?
   - aliases: are autosomal dominant nocturnal frontal lobe epilepsy, autosomal dominant nocturnal frontal lobe epilepsy
221. `medquad_13879` — What is (are) Hereditary sensory and autonomic neuropathy ?
   - aliases: are hereditary sensory and autonomic neuropathy, hereditary sensory and autonomic neuropathy
222. `medquad_13983` — What is (are) Kyrle disease ?
   - aliases: are kyrle disease, kyrle disease
223. `medquad_14239` — What is (are) Pudendal Neuralgia ?
   - aliases: are pudendal neuralgia, pudendal neuralgia
224. `medquad_14281` — What is (are) Prothrombin thrombophilia ?
   - aliases: are prothrombin thrombophilia, prothrombin thrombophilia
225. `medquad_14355` — What is (are) Syndactyly type 3 ?
   - aliases: are syndactyly type 3, syndactyly type 3
226. `medquad_14358` — What is (are) Opitz G/BBB syndrome ?
   - aliases: are opitz g bbb syndrome, opitz g bbb syndrome
227. `medquad_14488` — What is (are) Fitz-Hugh-Curtis syndrome ?
   - aliases: are fitz hugh curtis syndrome, fitz hugh curtis syndrome
228. `medquad_14520` — What is (are) Kawasaki syndrome ?
   - aliases: are kawasaki syndrome, kawasaki syndrome
229. `medquad_14857` — What is (are) Osteopetrosis autosomal dominant type 1 ?
   - aliases: are osteopetrosis autosomal dominant type 1, osteopetrosis autosomal dominant type 1
230. `medquad_14867` — What is (are) X-linked creatine deficiency ?
   - aliases: are x linked creatine deficiency, x linked creatine deficiency
231. `medquad_14909` — What is (are) Progressive multifocal leukoencephalopathy ?
   - aliases: are progressive multifocal leukoencephalopathy, progressive multifocal leukoencephalopathy
232. `medquad_14982` — What is (are) Orofaciodigital syndrome 2 ?
   - aliases: are orofaciodigital syndrome 2, orofaciodigital syndrome 2
233. `medquad_15083` — What is (are) Henoch-Schonlein purpura ?
   - aliases: are henoch schonlein purpura, henoch schonlein purpura
234. `medquad_15147` — What is (are) Periodic fever, aphthous stomatitis, pharyngitis and adenitis ?
   - aliases: are periodic fever aphthous stomatitis pharyngitis and adenitis, periodic fever aphthous stomatitis pharyngitis and adenitis
235. `medquad_15236` — What is (are) Hypertryptophanemia ?
   - aliases: are hypertryptophanemia, hypertryptophanemia
236. `medquad_15423` — What is (are) Notalgia paresthetica ?
   - aliases: are notalgia paresthetica, notalgia paresthetica
237. `medquad_15488` — What is (are) Congenitally corrected transposition of the great arteries ?
   - aliases: are congenitally corrected transposition of the great arteries, congenitally corrected transposition of the great arteries
238. `medquad_15569` — What is (are) Fowler's syndrome ?
   - aliases: are fowler s syndrome, fowler s syndrome
239. `medquad_15773` — What is (are) Hereditary mucoepithelial dysplasia ?
   - aliases: are hereditary mucoepithelial dysplasia, hereditary mucoepithelial dysplasia
240. `medquad_15906` — What is (are) Fibrolamellar carcinoma ?
   - aliases: are fibrolamellar carcinoma, fibrolamellar carcinoma
241. `medquad_16403` — What is (are) Pseudopelade of Brocq ?
   - aliases: are pseudopelade of brocq, pseudopelade of brocq

### inheritance

242. `medquad_5801` — Is alpha thalassemia inherited ?
   - aliases: alpha thalassemia
243. `medquad_5851` — Is Niemann-Pick disease inherited ?
   - aliases: niemann pick disease
244. `medquad_6286` — Is paroxysmal nocturnal hemoglobinuria inherited ?
   - aliases: paroxysmal nocturnal hemoglobinuria
245. `medquad_6371` — Is Sandhoff disease inherited ?
   - aliases: sandhoff disease
246. `medquad_6456` — Is hyperferritinemia-cataract syndrome inherited ?
   - aliases: hyperferritinemia cataract syndrome
247. `medquad_6591` — Is Aarskog-Scott syndrome inherited ?
   - aliases: aarskog scott syndrome
248. `medquad_6671` — Is preeclampsia inherited ?
   - aliases: preeclampsia
249. `medquad_6901` — Is CAV3-related distal myopathy inherited ?
   - aliases: cav3 related distal myopathy
250. `medquad_7186` — Is Andersen-Tawil syndrome inherited ?
   - aliases: andersen tawil syndrome
251. `medquad_7196` — Is isolated ectopia lentis inherited ?
   - aliases: isolated ectopia lentis
252. `medquad_7216` — Is osteoporosis-pseudoglioma syndrome inherited ?
   - aliases: osteoporosis pseudoglioma syndrome
253. `medquad_7226` — Is branchio-oculo-facial syndrome inherited ?
   - aliases: branchio oculo facial syndrome
254. `medquad_7361` — Is warfarin resistance inherited ?
   - aliases: warfarin resistance
255. `medquad_7501` — Is congenital mirror movement disorder inherited ?
   - aliases: congenital mirror movement disorder
256. `medquad_7696` — Is mycosis fungoides inherited ?
   - aliases: mycosis fungoides
257. `medquad_7821` — Is horizontal gaze palsy with progressive scoliosis inherited ?
   - aliases: horizontal gaze palsy with progressive scoliosis
258. `medquad_7846` — Is Proteus syndrome inherited ?
   - aliases: proteus syndrome
259. `medquad_8021` — Is Meige disease inherited ?
   - aliases: meige disease
260. `medquad_8081` — Is atelosteogenesis type 3 inherited ?
   - aliases: atelosteogenesis type 3
261. `medquad_8101` — Is ring chromosome 14 syndrome inherited ?
   - aliases: ring chromosome 14 syndrome
262. `medquad_8131` — Is adenosine deaminase deficiency inherited ?
   - aliases: adenosine deaminase deficiency
263. `medquad_8176` — Is Ellis-van Creveld syndrome inherited ?
   - aliases: ellis van creveld syndrome
264. `medquad_8346` — Is mucopolysaccharidosis type I inherited ?
   - aliases: mucopolysaccharidosis type i
265. `medquad_8666` — Is Diamond-Blackfan anemia inherited ?
   - aliases: diamond blackfan anemia
266. `medquad_9066` — Is essential tremor inherited ?
   - aliases: essential tremor
267. `medquad_9086` — Is multiple mitochondrial dysfunctions syndrome inherited ?
   - aliases: multiple mitochondrial dysfunctions syndrome
268. `medquad_9146` — Is juvenile primary osteoporosis inherited ?
   - aliases: juvenile primary osteoporosis
269. `medquad_9401` — Is phenylketonuria inherited ?
   - aliases: phenylketonuria
270. `medquad_9606` — Is congenital generalized lipodystrophy inherited ?
   - aliases: congenital generalized lipodystrophy
271. `medquad_9861` — Is keratoderma with woolly hair inherited ?
   - aliases: keratoderma with woolly hair
272. `medquad_10076` — Is phosphoribosylpyrophosphate synthetase superactivity inherited ?
   - aliases: phosphoribosylpyrophosphate synthetase superactivity
273. `medquad_10101` — Is 5-alpha reductase deficiency inherited ?
   - aliases: 5 alpha reductase deficiency
274. `medquad_10171` — Is Kallmann syndrome inherited ?
   - aliases: kallmann syndrome
275. `medquad_10276` — Is glutaric acidemia type I inherited ?
   - aliases: glutaric acidemia type i
276. `medquad_10286` — Is nonsyndromic hearing loss inherited ?
   - aliases: nonsyndromic hearing loss
277. `medquad_10311` — Is CHMP2B-related frontotemporal dementia inherited ?
   - aliases: chmp2b related frontotemporal dementia
278. `medquad_10336` — Is MPV17-related hepatocerebral mitochondrial DNA depletion syndrome inherited ?
   - aliases: mpv17 related hepatocerebral mitochondrial dna depletion syndrome
279. `medquad_10366` — Is mandibuloacral dysplasia inherited ?
   - aliases: mandibuloacral dysplasia
280. `medquad_10476` — Is congenital sucrase-isomaltase deficiency inherited ?
   - aliases: congenital sucrase isomaltase deficiency
281. `medquad_10621` — Is hypokalemic periodic paralysis inherited ?
   - aliases: hypokalemic periodic paralysis
282. `medquad_10626` — Is Townes-Brocks Syndrome inherited ?
   - aliases: townes brocks syndrome
283. `medquad_10726` — Is microcephaly-capillary malformation syndrome inherited ?
   - aliases: microcephaly capillary malformation syndrome
284. `medquad_10756` — Is dyskeratosis congenita inherited ?
   - aliases: dyskeratosis congenita
285. `medquad_10851` — Is hyperlysinemia inherited ?
   - aliases: hyperlysinemia
286. `medquad_12464` — Is VLCAD deficiency inherited ?
   - aliases: vlcad deficiency
287. `medquad_12969` — Is Duchenne muscular dystrophy inherited ?
   - aliases: duchenne muscular dystrophy
288. `medquad_14413` — Is Frontal fibrosing alopecia inherited ?
   - aliases: frontal fibrosing alopecia
289. `medquad_14502` — Is Fuchs endothelial corneal dystrophy inherited ?
   - aliases: fuchs endothelial corneal dystrophy
290. `medquad_14719` — Is Cowden syndrome inherited ?
   - aliases: cowden syndrome
291. `medquad_15159` — Is Stargardt disease inherited ?
   - aliases: stargardt disease
292. `medquad_15629` — Is Adenoid cystic carcinoma inherited ?
   - aliases: adenoid cystic carcinoma

### prognosis

293. `medquad_316` — What is the outlook for Batten Disease ?
   - aliases: batten disease
294. `medquad_376` — What is the outlook for Cavernous Malformation ?
   - aliases: cavernous malformation
295. `medquad_640` — What is the outlook for Melkersson-Rosenthal Syndrome ?
   - aliases: melkersson rosenthal syndrome
296. `medquad_800` — What is the outlook for Piriformis Syndrome ?
   - aliases: piriformis syndrome
297. `medquad_812` — What is the outlook for Klippel Feil Syndrome ?
   - aliases: klippel feil syndrome
298. `medquad_888` — What is the outlook for Restless Legs Syndrome ?
   - aliases: restless legs syndrome
299. `medquad_904` — What is the outlook for Schizencephaly ?
   - aliases: schizencephaly
300. `medquad_976` — What is the outlook for Incontinentia Pigmenti ?
   - aliases: incontinentia pigmenti
301. `medquad_1180` — What is the outlook for Tethered Spinal Cord Syndrome ?
   - aliases: tethered spinal cord syndrome
302. `medquad_1268` — What is the outlook for Porencephaly ?
   - aliases: porencephaly
303. `medquad_3169` — What is the outlook for Small Intestine Cancer ?
   - aliases: small intestine cancer

### stages

304. `medquad_2580` — What are the stages of AIDS-Related Lymphoma ?
   - aliases: aids related lymphoma
305. `medquad_2614` — What are the stages of Nasopharyngeal Cancer ?
   - aliases: nasopharyngeal cancer
306. `medquad_2750` — What are the stages of Salivary Gland Cancer ?
   - aliases: salivary gland cancer
307. `medquad_3276` — What are the stages of Prostate Cancer ?
   - aliases: prostate cancer

### susceptibility

308. `medquad_55` — Who is at risk for Alkhurma Hemorrhagic Fever (AHF)? ?
   - aliases: alkhurma hemorrhagic fever ahf, alkhurma hemorrhagic fever
309. `medquad_181` — Who is at risk for Parasites - Fascioliasis (Fasciola Infection)? ?
   - aliases: parasites fascioliasis fasciola infection, fasciola infection, parasites fascioliasis, fascioliasis
310. `medquad_193` — Who is at risk for Parasites - Angiostrongyliasis (also known as Angiostrongylus Infection)? ?
   - aliases: parasites angiostrongyliasis also known as angiostrongylus infection,  angiostrongylus infection, angiostrongylus infection, parasites angiostrongyliasis, angiostrongyliasis
311. `medquad_256` — Who is at risk for Kyasanur Forest Disease (KFD)? ?
   - aliases: kyasanur forest disease kfd, kyasanur forest disease
312. `medquad_1543` — Who is at risk for I Can Lower My Risk for Type 2 Diabetes: A Guide for American Indians? ?
   - aliases: i can lower my risk for type 2 diabetes a guide for american indians
313. `medquad_1643` — Who is at risk for What I need to know about Diverticular Disease? ?
   - aliases: what i need to know about diverticular disease
314. `medquad_2400` — Who is at risk for Urinary Tract Infections in Children? ?
   - aliases: urinary tract infections in children
315. `medquad_3176` — Who is at risk for Testicular Cancer? ?
   - aliases: testicular cancer
316. `medquad_3486` — Who is at risk for Peripheral Arterial Disease (P.A.D.)? ?
   - aliases: peripheral arterial disease p a d, p a d, peripheral arterial disease
317. `medquad_4207` — Who is at risk for Childhood Interstitial Lung Disease? ?
   - aliases: childhood interstitial lung disease
318. `medquad_4400` — Who is at risk for Atrial Fibrillation? ?
   - aliases: atrial fibrillation
319. `medquad_4532` — Who is at risk for Deep Vein Thrombosis? ?
   - aliases: deep vein thrombosis

### symptom

320. `medquad_1873` — What are the symptoms of Abdominal Adhesions ?
   - aliases: abdominal adhesions
321. `medquad_2208` — What are the symptoms of What I need to know about Kidney Stones ?
   - aliases: what i need to know about kidney stones
322. `medquad_2267` — What are the symptoms of Pyelonephritis: Kidney Infection ?
   - aliases: pyelonephritis kidney infection
323. `medquad_2326` — What are the symptoms of Hemorrhoids ?
   - aliases: hemorrhoids
324. `medquad_2806` — What are the symptoms of Oropharyngeal Cancer ?
   - aliases: oropharyngeal cancer
325. `medquad_3024` — What are the symptoms of Endometrial Cancer ?
   - aliases: endometrial cancer
326. `medquad_3039` — What are the symptoms of Childhood Rhabdomyosarcoma ?
   - aliases: childhood rhabdomyosarcoma
327. `medquad_3090` — What are the symptoms of Ovarian Germ Cell Tumors ?
   - aliases: ovarian germ cell tumors
328. `medquad_3648` — What are the symptoms of Heart Failure ?
   - aliases: heart failure
329. `medquad_3789` — What are the symptoms of Heart Attack ?
   - aliases: heart attack
330. `medquad_3976` — What are the symptoms of Paget's Disease of Bone ?
   - aliases: paget s disease of bone
331. `medquad_4182` — What are the symptoms of Sarcoidosis ?
   - aliases: sarcoidosis
332. `medquad_4288` — What are the symptoms of Pneumonia ?
   - aliases: pneumonia
333. `medquad_4446` — What are the symptoms of Polycythemia Vera ?
   - aliases: polycythemia vera
334. `medquad_11029` — What are the symptoms of Congenital disorder of glycosylation type I/IIX ?
   - aliases: congenital disorder of glycosylation type i iix
335. `medquad_11118` — What are the symptoms of Renal tubular acidosis, distal, type 3 ?
   - aliases: renal tubular acidosis distal type 3
336. `medquad_11149` — What are the symptoms of Hypomagnesemia primary ?
   - aliases: hypomagnesemia primary
337. `medquad_11235` — What are the symptoms of Brooks Wisniewski Brown syndrome ?
   - aliases: brooks wisniewski brown syndrome
338. `medquad_11327` — What are the symptoms of Rett syndrome ?
   - aliases: rett syndrome
339. `medquad_11506` — What are the symptoms of Multiple pterygium syndrome lethal type ?
   - aliases: multiple pterygium syndrome lethal type
340. `medquad_11526` — What are the symptoms of Benign schwannoma ?
   - aliases: benign schwannoma
341. `medquad_11609` — What are the symptoms of Hypoplastic left heart syndrome ?
   - aliases: hypoplastic left heart syndrome
342. `medquad_11641` — What are the symptoms of Craniosynostosis-mental retardation syndrome of Lin and Gettig ?
   - aliases: craniosynostosis mental retardation syndrome of lin and gettig
343. `medquad_11763` — What are the symptoms of Papillary thyroid carcinoma ?
   - aliases: papillary thyroid carcinoma
344. `medquad_11861` — What are the symptoms of Autosomal dominant compelling helio ophthalmic outburst syndrome ?
   - aliases: autosomal dominant compelling helio ophthalmic outburst syndrome
345. `medquad_11894` — What are the symptoms of Paroxysmal extreme pain disorder ?
   - aliases: paroxysmal extreme pain disorder
346. `medquad_12098` — What are the symptoms of Zunich neuroectodermal syndrome ?
   - aliases: zunich neuroectodermal syndrome
347. `medquad_12130` — What are the symptoms of Lipidosis with triglycerid storage disease ?
   - aliases: lipidosis with triglycerid storage disease
348. `medquad_12236` — What are the symptoms of Escobar syndrome, type B ?
   - aliases: escobar syndrome type b
349. `medquad_12418` — What are the symptoms of Paralysis agitans, juvenile, of Hunt ?
   - aliases: paralysis agitans juvenile of hunt
350. `medquad_12422` — What are the symptoms of Factor XIII deficiency ?
   - aliases: factor xiii deficiency
351. `medquad_12433` — What are the symptoms of Long QT syndrome 1 ?
   - aliases: long qt syndrome 1
352. `medquad_12449` — What are the symptoms of Optic atrophy 2 ?
   - aliases: optic atrophy 2
353. `medquad_12504` — What are the symptoms of Dihydropteridine reductase deficiency ?
   - aliases: dihydropteridine reductase deficiency
354. `medquad_12551` — What are the symptoms of Transcobalamin 1 deficiency ?
   - aliases: transcobalamin 1 deficiency
355. `medquad_12608` — What are the symptoms of Alopecia areata ?
   - aliases: alopecia areata
356. `medquad_12779` — What are the symptoms of FG syndrome 4 ?
   - aliases: fg syndrome 4
357. `medquad_12793` — What are the symptoms of Rienhoff syndrome ?
   - aliases: rienhoff syndrome
358. `medquad_12911` — What are the symptoms of Cholesteatoma ?
   - aliases: cholesteatoma
359. `medquad_13074` — What are the symptoms of N-acetylglutamate synthetase deficiency ?
   - aliases: n acetylglutamate synthetase deficiency
360. `medquad_13095` — What are the symptoms of Krabbe disease atypical due to Saposin A deficiency ?
   - aliases: krabbe disease atypical due to saposin a deficiency
361. `medquad_13141` — What are the symptoms of Malignant hyperthermia susceptibility type 3 ?
   - aliases: malignant hyperthermia susceptibility type 3
362. `medquad_13145` — What are the symptoms of Macular dystrophy, atypical vitelliform ?
   - aliases: macular dystrophy atypical vitelliform
363. `medquad_13193` — What are the symptoms of Tetraamelia with ectodermal dysplasia and lacrimal duct abnormalities ?
   - aliases: tetraamelia with ectodermal dysplasia and lacrimal duct abnormalities
364. `medquad_13230` — What are the symptoms of Mucopolysaccharidosis type I ?
   - aliases: mucopolysaccharidosis type i
365. `medquad_13316` — What are the symptoms of Spondyloepimetaphyseal dysplasia with multiple dislocations ?
   - aliases: spondyloepimetaphyseal dysplasia with multiple dislocations
366. `medquad_13317` — What are the symptoms of Bangstad syndrome ?
   - aliases: bangstad syndrome
367. `medquad_13338` — What are the symptoms of Spondyloepimetaphyseal dysplasia Shohat type ?
   - aliases: spondyloepimetaphyseal dysplasia shohat type
368. `medquad_13594` — What are the symptoms of Phosphoglycerate kinase deficiency ?
   - aliases: phosphoglycerate kinase deficiency
369. `medquad_13624` — What are the symptoms of Angiomatosis, diffuse corticomeningeal, of Divry and Van Bogaert ?
   - aliases: angiomatosis diffuse corticomeningeal of divry and van bogaert
370. `medquad_13730` — What are the symptoms of Hepatic lipase deficiency ?
   - aliases: hepatic lipase deficiency
371. `medquad_13746` — What are the symptoms of Epidermolysis bullosa simplex, localized ?
   - aliases: epidermolysis bullosa simplex localized
372. `medquad_13767` — What are the symptoms of Dyskeratosis congenita autosomal recessive ?
   - aliases: dyskeratosis congenita autosomal recessive
373. `medquad_13777` — What are the symptoms of Osteogenesis imperfecta ?
   - aliases: osteogenesis imperfecta
374. `medquad_13825` — What are the symptoms of Urachal cyst ?
   - aliases: urachal cyst
375. `medquad_13833` — What are the symptoms of Diabetes mellitus type 1 ?
   - aliases: diabetes mellitus type 1
376. `medquad_13865` — What are the symptoms of Tay-Sachs disease ?
   - aliases: tay sachs disease
377. `medquad_13931` — What are the symptoms of Blepharophimosis, ptosis, and epicanthus inversus syndrome type 2 ?
   - aliases: blepharophimosis ptosis and epicanthus inversus syndrome type 2
378. `medquad_14038` — What are the symptoms of Dextrocardia with unusual facies and microphthalmia ?
   - aliases: dextrocardia with unusual facies and microphthalmia
379. `medquad_14083` — What are the symptoms of Madelung disease ?
   - aliases: madelung disease
380. `medquad_14288` — What are the symptoms of Der Kaloustian Mcintosh Silver syndrome ?
   - aliases: der kaloustian mcintosh silver syndrome
381. `medquad_14611` — What are the symptoms of Snyder-Robinson syndrome ?
   - aliases: snyder robinson syndrome
382. `medquad_14700` — What are the symptoms of Uropathy distal obstructive polydactyly ?
   - aliases: uropathy distal obstructive polydactyly
383. `medquad_14794` — What are the symptoms of Macular dystrophy, concentric annular ?
   - aliases: macular dystrophy concentric annular
384. `medquad_14923` — What are the symptoms of Juvenile retinoschisis ?
   - aliases: juvenile retinoschisis
385. `medquad_14957` — What are the symptoms of Costello syndrome ?
   - aliases: costello syndrome
386. `medquad_15054` — What are the symptoms of Neonatal progeroid syndrome ?
   - aliases: neonatal progeroid syndrome
387. `medquad_15222` — What are the symptoms of Metaphyseal acroscyphodysplasia ?
   - aliases: metaphyseal acroscyphodysplasia
388. `medquad_15225` — What are the symptoms of Miller syndrome ?
   - aliases: miller syndrome
389. `medquad_15267` — What are the symptoms of Bietti crystalline corneoretinal dystrophy ?
   - aliases: bietti crystalline corneoretinal dystrophy
390. `medquad_15337` — What are the symptoms of Bardet-Biedl syndrome 5 ?
   - aliases: bardet biedl syndrome 5
391. `medquad_15498` — What are the symptoms of Midphalangeal hair ?
   - aliases: midphalangeal hair
392. `medquad_15505` — What are the symptoms of Jervell Lange-Nielsen syndrome ?
   - aliases: jervell lange nielsen syndrome
393. `medquad_15554` — What are the symptoms of 18 Hydroxylase deficiency ?
   - aliases: 18 hydroxylase deficiency
394. `medquad_15574` — What are the symptoms of Nestor-guillermo progeria syndrome ?
   - aliases: nestor guillermo progeria syndrome
395. `medquad_15623` — What are the symptoms of Biotinidase deficiency ?
   - aliases: biotinidase deficiency
396. `medquad_15879` — What are the symptoms of Treacher Collins syndrome 3 ?
   - aliases: treacher collins syndrome 3
397. `medquad_15913` — What are the symptoms of Vertebral fusion posterior lumbosacral blepharoptosis ?
   - aliases: vertebral fusion posterior lumbosacral blepharoptosis
398. `medquad_15947` — What are the symptoms of IVIC syndrome ?
   - aliases: ivic syndrome
399. `medquad_16010` — What are the symptoms of Usher syndrome, type 1B ?
   - aliases: usher syndrome type 1b
400. `medquad_16171` — What are the symptoms of Microcephaly, holoprosencephaly, and intrauterine growth retardation ?
   - aliases: microcephaly holoprosencephaly and intrauterine growth retardation
401. `medquad_16199` — What are the symptoms of Herrmann syndrome ?
   - aliases: herrmann syndrome
402. `medquad_16358` — What are the symptoms of MECP2 duplication syndrome ?
   - aliases: mecp2 duplication syndrome

### treatment

403. `medquad_106` — What are the treatments for Parasites - Hookworm ?
   - aliases: parasites hookworm, hookworm
404. `medquad_116` — What are the treatments for Nocardiosis ?
   - aliases: nocardiosis
405. `medquad_235` — What are the treatments for Tuberculosis (TB) ?
   - aliases: tuberculosis tb, tuberculosis
406. `medquad_483` — What are the treatments for Lambert-Eaton Myasthenic Syndrome ?
   - aliases: lambert eaton myasthenic syndrome
407. `medquad_775` — What are the treatments for Multiple Sclerosis ?
   - aliases: multiple sclerosis
408. `medquad_819` — What are the treatments for Opsoclonus Myoclonus ?
   - aliases: opsoclonus myoclonus
409. `medquad_883` — What are the treatments for Kearns-Sayre Syndrome ?
   - aliases: kearns sayre syndrome
410. `medquad_951` — What are the treatments for Paroxysmal Choreoathetosis ?
   - aliases: paroxysmal choreoathetosis
411. `medquad_1051` — What are the treatments for Encephaloceles ?
   - aliases: encephaloceles
412. `medquad_1307` — What are the treatments for Essential Tremor ?
   - aliases: essential tremor
413. `medquad_1645` — What are the treatments for What I need to know about Diverticular Disease ?
   - aliases: what i need to know about diverticular disease
414. `medquad_2279` — What are the treatments for Primary Sclerosing Cholangitis ?
   - aliases: primary sclerosing cholangitis
415. `medquad_2377` — What are the treatments for Cushing's Syndrome ?
   - aliases: cushing s syndrome
416. `medquad_2848` — What are the treatments for Rectal Cancer ?
   - aliases: rectal cancer
417. `medquad_2978` — What are the treatments for Lip and Oral Cavity Cancer ?
   - aliases: lip and oral cavity cancer
418. `medquad_3309` — What are the treatments for Gout ?
   - aliases: gout
419. `medquad_3368` — What are the treatments for Lung Cancer ?
   - aliases: lung cancer
420. `medquad_3552` — What are the treatments for COPD ?
   - aliases: copd
421. `medquad_3655` — What are the treatments for Heart Failure ?
   - aliases: heart failure
422. `medquad_3753` — What are the treatments for Alzheimer's Disease ?
   - aliases: alzheimer s disease
423. `medquad_3782` — What are the treatments for Psoriasis ?
   - aliases: psoriasis
424. `medquad_3928` — What are the treatments for Parkinson's Disease ?
   - aliases: parkinson s disease
425. `medquad_4083` — What are the treatments for Congenital Heart Defects ?
   - aliases: congenital heart defects
426. `medquad_4593` — What are the treatments for Idiopathic Pulmonary Fibrosis ?
   - aliases: idiopathic pulmonary fibrosis
427. `medquad_5607` — What are the treatments for congenital stromal corneal dystrophy ?
   - aliases: congenital stromal corneal dystrophy
428. `medquad_5702` — What are the treatments for biotinidase deficiency ?
   - aliases: biotinidase deficiency
429. `medquad_5877` — What are the treatments for severe congenital neutropenia ?
   - aliases: severe congenital neutropenia
430. `medquad_6012` — What are the treatments for Aicardi syndrome ?
   - aliases: aicardi syndrome
431. `medquad_6222` — What are the treatments for familial hyperaldosteronism ?
   - aliases: familial hyperaldosteronism
432. `medquad_6232` — What are the treatments for otospondylomegaepiphyseal dysplasia ?
   - aliases: otospondylomegaepiphyseal dysplasia
433. `medquad_6517` — What are the treatments for CHOPS syndrome ?
   - aliases: chops syndrome
434. `medquad_6777` — What are the treatments for autosomal recessive congenital stationary night blindness ?
   - aliases: autosomal recessive congenital stationary night blindness
435. `medquad_6887` — What are the treatments for cerebral autosomal recessive arteriopathy with subcortical infarcts and leukoencephalopathy ?
   - aliases: cerebral autosomal recessive arteriopathy with subcortical infarcts and leukoencephalopathy
436. `medquad_6967` — What are the treatments for hereditary pancreatitis ?
   - aliases: hereditary pancreatitis
437. `medquad_7002` — What are the treatments for otopalatodigital syndrome type 2 ?
   - aliases: otopalatodigital syndrome type 2
438. `medquad_7362` — What are the treatments for warfarin resistance ?
   - aliases: warfarin resistance
439. `medquad_7457` — What are the treatments for Cohen syndrome ?
   - aliases: cohen syndrome
440. `medquad_7467` — What are the treatments for nemaline myopathy ?
   - aliases: nemaline myopathy
441. `medquad_7577` — What are the treatments for spinal muscular atrophy with respiratory distress type 1 ?
   - aliases: spinal muscular atrophy with respiratory distress type 1
442. `medquad_7707` — What are the treatments for Muenke syndrome ?
   - aliases: muenke syndrome
443. `medquad_7757` — What are the treatments for Wagner syndrome ?
   - aliases: wagner syndrome
444. `medquad_7892` — What are the treatments for Miller syndrome ?
   - aliases: miller syndrome
445. `medquad_7962` — What are the treatments for cone-rod dystrophy ?
   - aliases: cone rod dystrophy
446. `medquad_8067` — What are the treatments for collagen VI-related myopathy ?
   - aliases: collagen vi related myopathy
447. `medquad_8147` — What are the treatments for Legius syndrome ?
   - aliases: legius syndrome
448. `medquad_8667` — What are the treatments for Diamond-Blackfan anemia ?
   - aliases: diamond blackfan anemia
449. `medquad_8742` — What are the treatments for caudal regression syndrome ?
   - aliases: caudal regression syndrome
450. `medquad_9012` — What are the treatments for cardiofaciocutaneous syndrome ?
   - aliases: cardiofaciocutaneous syndrome
451. `medquad_9127` — What are the treatments for centronuclear myopathy ?
   - aliases: centronuclear myopathy
452. `medquad_9232` — What are the treatments for Lafora progressive myoclonus epilepsy ?
   - aliases: lafora progressive myoclonus epilepsy
453. `medquad_9347` — What are the treatments for X-linked immunodeficiency with magnesium defect, Epstein-Barr virus infection, and neoplasia ?
   - aliases: x linked immunodeficiency with magnesium defect epstein barr virus infection and neoplasia
454. `medquad_9362` — What are the treatments for infantile systemic hyalinosis ?
   - aliases: infantile systemic hyalinosis
455. `medquad_9482` — What are the treatments for Emery-Dreifuss muscular dystrophy ?
   - aliases: emery dreifuss muscular dystrophy
456. `medquad_9617` — What are the treatments for multiminicore disease ?
   - aliases: multiminicore disease
457. `medquad_9722` — What are the treatments for otopalatodigital syndrome type 1 ?
   - aliases: otopalatodigital syndrome type 1
458. `medquad_9912` — What are the treatments for Unverricht-Lundborg disease ?
   - aliases: unverricht lundborg disease
459. `medquad_9957` — What are the treatments for nail-patella syndrome ?
   - aliases: nail patella syndrome
460. `medquad_10397` — What are the treatments for abetalipoproteinemia ?
   - aliases: abetalipoproteinemia
461. `medquad_10827` — What are the treatments for familial encephalopathy with neuroserpin inclusion bodies ?
   - aliases: familial encephalopathy with neuroserpin inclusion bodies
462. `medquad_10842` — What are the treatments for dihydropyrimidine dehydrogenase deficiency ?
   - aliases: dihydropyrimidine dehydrogenase deficiency
463. `medquad_11589` — What are the treatments for Type 1 plasminogen deficiency ?
   - aliases: type 1 plasminogen deficiency
464. `medquad_12423` — What are the treatments for Factor XIII deficiency ?
   - aliases: factor xiii deficiency
465. `medquad_12742` — What are the treatments for Stiff person syndrome ?
   - aliases: stiff person syndrome
466. `medquad_13470` — What are the treatments for Langerhans cell histiocytosis ?
   - aliases: langerhans cell histiocytosis
467. `medquad_13491` — What are the treatments for Livedoid vasculopathy ?
   - aliases: livedoid vasculopathy
468. `medquad_14044` — What are the treatments for Stevens-Johnson syndrome ?
   - aliases: stevens johnson syndrome
469. `medquad_14132` — What are the treatments for Hypotrichosis simplex ?
   - aliases: hypotrichosis simplex
470. `medquad_14478` — What are the treatments for Multiple myeloma ?
   - aliases: multiple myeloma
471. `medquad_15017` — What are the treatments for Bell's palsy ?
   - aliases: bell s palsy
472. `medquad_16008` — What are the treatments for Schwannomatosis ?
   - aliases: schwannomatosis

## Skipped queries (no extractable entity)

- `medquad_18` — how can these diseases be treated for Marine Toxins ?
- `medquad_70` — How to prevent Parasites - Baylisascaris infection ?
- `medquad_305` — what research (or clinical trials) is being done for Syncope ?
- `medquad_689` — what research (or clinical trials) is being done for Neurological Consequences of Cytomegalovirus Infection ?
- `medquad_869` — what research (or clinical trials) is being done for Spina Bifida ?
- `medquad_1029` — what research (or clinical trials) is being done for Agnosia ?
- `medquad_1041` — what research (or clinical trials) is being done for Dementia ?
- `medquad_1253` — what research (or clinical trials) is being done for Mitochondrial Myopathy ?
- `medquad_1514` — What to do for Urinary Tract Infection In Adults ?
- `medquad_1657` — What to do for Kidney Failure: Choosing a Treatment That's Right for You ?
- `medquad_1898` — What to do for Renal Artery Stenosis ?
- `medquad_1986` — What to do for Causes of Diabetes ?
- `medquad_1997` — What to do for Urinary Retention ?
- `medquad_2168` — How to prevent Gastritis ?
- `medquad_2470` — What to do for Medullary Sponge Kidney ?
- `medquad_3542` — How to prevent COPD ?
- `medquad_3592` — How to prevent Urinary Tract Infections ?
- `medquad_4090` — How to prevent Bronchitis ?
- `medquad_4335` — How to prevent Kawasaki Disease ?
- `medquad_4369` — How to prevent Pericarditis ?
- `medquad_4884` — Do you have information about Oil Spills
- `medquad_4942` — Do you have information about Medical Ethics
- `medquad_5007` — Do you have information about Blood Count Tests
- `medquad_5094` — Do you have information about Kidney Transplantation
- `medquad_5216` — Do you have information about Common Infant and Newborn Problems
- `medquad_5294` — Do you have information about Patient Safety
- `medquad_5354` — Do you have information about Chiropractic
- `medquad_5410` — Do you have information about Cancer Chemotherapy
