Si izkušen programer in inženir računalniškega vida (Computer Vision / AI). Tvoja naloga je, da na mojem lokalnem računalniku (Windows, Lenovo ThinkPad) raziščeš, izbereš najprimernejši nabor orodij in razviješ lokalno aplikacijo za analizo srčnega utripa (rPPG) in ocenjevanje fiziološke napetosti/stresa iz videoposnetkov.

### 1. Kontekst in omejitve strojne opreme

- **OS:** Windows 10/11
- **Strojna oprema:** Lenovo ThinkPad (predvidevaj CPU-prioritetno delovanje oziroma omejen GPU – predlagaj lahke in hitre rešitve, ki ne zahtevajo zmogljive NVIDIA kartice).
- **Vhodni podatki:** Povezava do YouTube videoposnetka (ali lokalna `.mp4` datoteka).

### 2. Prvi korak: Tehnična raziskava (naredi pred kodiranjem)

Preden začneš pisati kodo, preveri in mi kratko utemelji najboljšo kombinacijo orodij glede na hitrost in natančnost na Lenovo ThinkPadu:

1. **Prenos videa:** `yt-dlp` (preveri potrebo po `ffmpeg`).
2. **Zaznavanje obraza in ROI (Region of Interest – čelo, lica):** MediaPipe Face Mesh vs. OpenCV (Haar/DNN).
3. **rPPG algoritem za izračun srčnega utripa (BPM):** Primerjaj hitrost in robustnost na premikanje ter kompresijo YouTube videa med:
   - klasičnimi metodami (npr. POS, CHROM, zelena komponenta + FFT/bandpass filter iz knjižnic kot so `pyVHR`, `rPPG-Toolbox` ali lastna implementacija v `SciPy`/`NumPy`),
   - lahkimi nevronskimi mrežami (če delujejo dovolj hitro na CPU).
4. **Omejitev glede »laži«:** Znanstveno in tehnično pojasni, zakaj se laganja ne da zanesljivo zaznati. Namesto tega zasnuj **indeks fiziološke napetosti / stresa (Stress / Arousal Score)** in **stopnjo zanesljivosti meritve (Signal Quality / Confidence Level)** na podlagi:
   - stabilnosti rPPG signala (razmerje signal-šum / SNR),
   - variabilnosti srčnega utripa (HRV) in nenadnih skokov pulza (delta BPM),
   - dodatnih vizualnih kazalnikov (npr. pogostost mežikanja prek MediaPipe ali mikrogibi glave, če ne upočasni preveč delovanja).

### 3. Funkcionalne zahteve aplikacije

- **Dva načina uporabe (ali enostaven preklop):**
  1. **Lokalna spletna stran** (npr. prek `Streamlit`, `Gradio` ali `FastAPI`), kjer vnesem YouTube URL ali naložim video.
  2. **Ukazna vrstica (CLI):** ukaz tipa `python analyze.py --url "<YOUTUBE_URL>"` ali `--file "<POT>"`.
- **Izhodni rezultat:**
  - Označen in izvožen videoposnetek (`.mp4`), kjer so na obrazu (ali v kotu) v realnem času izrisani: trenutni **BPM**, **Confidence/SNR %**, **Stress/Arousal indikator** in po želji kratek časovni graf.
  - Povzetek analize (povprečni, min/max BPM in časovni žigi največjih odstopanj/skokov pulza).
- **Zmogljivost:** Optimiziraj obdelavo tako, da aplikacija teče hitro (npr. z opcijo znižanja ločljivosti pri analizi ali izbire časovnega izseka videa `start`–`end`).

### 4. Kako začni

1. Najprej mi na kratko predstavi priporočeno arhitekturo, zakaj si izbral točno te metode za moj ThinkPad, ter točen seznam ukazov za namestitev (Python venv, `pip install ...`, `ffmpeg`).
2. Nato ustvari čisto strukturo projekta z datotekami (`requirements.txt`, moduli za prenos, analizo in vmesnik) ter podrobnimi navodili za zagon.