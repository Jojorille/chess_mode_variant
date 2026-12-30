1. **Sur Google Colab / Kaggle :** Activez le GPU (`Runtime > Change runtime type > GPU` ou `Accelerator > GPU`), clonez le dépôt puis installez `torch` si absent (`!pip install -q torch`).
2. **Lancer l'entraînement (Bataille Chess) :** Exécutez `!python train_bataille_bot.py --games 2000 --checkpoint-every 500` (détection automatique `cuda` / `cpu`, reprise possible via `--resume models/checkpoints/bataille_ckpt_500.json`).
   - **Poids générés :** `models/bataille_bot_1200.json` (< 5 Mo ; un `.pt` est aussi exporté en parallèle sous PyTorch).
3. **Lancer l'entraînement (Dame Cachée / Hidden Queen — Amateur ~1200 Elo) :** Exécutez `!python train_dame_cachee_bot.py --games 2000 --checkpoint-every 500` (détection automatique `cuda` / `cpu`, reprise possible via `--resume models/checkpoints/dame_cachee_ckpt_500.json`, ou `--precalibrate-only` pour régénérer les poids initiaux).
   - **Poids générés :** `models/dame_cachee_bot_1200.json` (< 5 Mo ; un `.pt` est aussi exporté en parallèle sous PyTorch).
4. **Lancer l'entraînement (Dame Cachée / Hidden Queen — Maître International ~2200–2400 Elo) :**
   - Sur **Kaggle Notebooks** (GPU T4 / P100 en arrière-plan via **Save Version > Save & Run All**), exécutez :
     ```bash
     !python train_dame_cachee_im.py --games 5000 --checkpoint-every 500 --max-moves 160
     !cp -f models/dame_cachee_bot_2200.* /kaggle/working/
     ```
   - Détection automatique `cuda` / `cpu` ; checkpoints automatiques toutes les 500 parties dans `models/checkpoints/dame_cachee_im_ckpt_<N>.json` (et `.pt` sous PyTorch).
   - Reprise depuis un checkpoint : `!python train_dame_cachee_im.py --games 3000 --resume models/checkpoints/dame_cachee_im_ckpt_500.pt` (ou `.json`).
   - Régénération rapide des poids initiaux jouables : `python train_dame_cachee_im.py --precalibrate-only`.
   - **Poids générés :** `models/dame_cachee_bot_2200.json` (~1,7 Mo, strictement < 15 Mo) et `models/dame_cachee_bot_2200.pt` (sous PyTorch). Copiés automatiquement vers `/kaggle/working/` si ce dossier existe.
5. **Lancer l'entraînement (Dame Cachée / Hidden Queen — Grand Maître ~2500–2700 Elo) :**
   - Sur **Kaggle Notebooks** (GPU T4 / P100 en arrière-plan via **Save Version > Save & Run All**), exécutez :
     ```python
     !test -d /kaggle/working/chess_mode_variant && (cd /kaggle/working/chess_mode_variant && git pull) || git clone https://github.com/Jojorille/chess_mode_variant.git /kaggle/working/chess_mode_variant
     %cd /kaggle/working/chess_mode_variant
     !python train_dame_cachee_gm.py --games 8000 --checkpoint-every 500 --max-moves 180
     !cp -f models/dame_cachee_bot_2600.* /kaggle/working/
     !ls -lh /kaggle/working/dame_cachee_bot_2600.*
     ```
   - Détection automatique `cuda` / `cpu` ; checkpoints automatiques toutes les 500 parties dans `models/checkpoints/dame_cachee_gm_ckpt_<N>.json` (et `.pt` sous PyTorch).
   - Reprise depuis un checkpoint (pour enchaîner plusieurs sessions Kaggle) :
     ```python
     !python train_dame_cachee_gm.py --games 4000 --resume models/checkpoints/dame_cachee_gm_ckpt_500.pt
     ```
   - Régénération rapide des poids initiaux jouables : `python train_dame_cachee_gm.py --precalibrate-only`.
   - **Poids générés :** `models/dame_cachee_bot_2600.json` (~2,7 Mo, strictement < 25 Mo) et `models/dame_cachee_bot_2600.pt` (sous PyTorch). Copiés automatiquement vers `/kaggle/working/` si ce dossier existe.
6. **Lancer l'entraînement (Clash Chess — Temps Réel — Amateur ~1200 Elo) :** Exécutez `!python train_clash_bot.py --games 2000 --checkpoint-every 250` (détection automatique `cuda` / `cpu`, PPO / Actor-Critic en *Self-Play* accéléré sans attente temps réel, reprise possible via `--resume models/checkpoints/clash_ckpt_250.pt` ou `.json`, ou `--precalibrate-only` pour régénérer les poids initiaux).
   - **Poids générés :** `models/clash_bot_1200.json` (< 5 Mo ; `models/clash_bot_1200.pt` est aussi exporté en parallèle sous PyTorch).
7. **Lancer l'entraînement (Clash Chess — Temps Réel — Maître International ~2200–2400 Elo) :**
   - Sur **Kaggle Notebooks** (GPU T4 / P100 en arrière-plan via **Save Version > Save & Run All**), exécutez :
     ```python
     !test -d /kaggle/working/chess_mode_variant && (cd /kaggle/working/chess_mode_variant && git pull) || git clone https://github.com/Jojorille/chess_mode_variant.git /kaggle/working/chess_mode_variant
     %cd /kaggle/working/chess_mode_variant
     !python train_clash_im.py --games 5000 --checkpoint-every 500
     !cp -f models/clash_bot_2200.* /kaggle/working/
     !ls -lh /kaggle/working/clash_bot_2200.*
     ```
   - Détection automatique `cuda` / `cpu` ; checkpoints automatiques toutes les 500 parties dans `models/checkpoints/clash_im_ckpt_<N>.json` (et `.pt` sous PyTorch).
   - Reprise depuis un checkpoint : `!python train_clash_im.py --games 3000 --resume models/checkpoints/clash_im_ckpt_500.pt` (ou `.json`).
   - Régénération rapide des poids initiaux jouables : `python train_clash_im.py --precalibrate-only`.
   - **Poids générés :** `models/clash_bot_2200.json` (~1,8 Mo, strictement < 15 Mo) et `models/clash_bot_2200.pt` (sous PyTorch). Copiés automatiquement vers `/kaggle/working/` si ce dossier existe.
8. **Déployer sur Render :** Placez `models/bataille_bot_1200.json`, `models/dame_cachee_bot_1200.json`, `models/dame_cachee_bot_2200.json`, `models/dame_cachee_bot_2600.json`, `models/clash_bot_1200.json` et `models/clash_bot_2200.json` (et `.pt` optionnels) dans le dossier `models/` à la racine du projet et poussez sur Git.
9. **Production sans GPU :** Le serveur Render charge uniquement `models/*.json` en pur Python (< 50 ms/coup pour Bataille/Dame Cachée Amateur, < 0,95 s/coup pour Dame Cachée IM et GM, et < 15 ms/décision pour Clash Chess Amateur et IM, aucune dépendance `torch` requise dans `requirements.txt`).
