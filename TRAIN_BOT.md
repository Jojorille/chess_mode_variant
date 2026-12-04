1. **Sur Google Colab / Kaggle :** Activez le GPU (`Runtime > Change runtime type > GPU` ou `Accelerator > GPU`), clonez le dépôt puis installez `torch` si absent (`!pip install -q torch`).
2. **Lancer l'entraînement :** Exécutez `!python train_bataille_bot.py --games 2000 --checkpoint-every 500` (détection automatique `cuda` / `cpu`, reprise possible via `--resume models/checkpoints/bataille_ckpt_500.json`).
3. **Récupérer les poids :** Téléchargez le fichier généré `models/bataille_bot_1200.json` (< 5 Mo ; un `.pt` est aussi exporté en parallèle sous PyTorch).
4. **Déployer sur Render :** Placez `bataille_bot_1200.json` dans le dossier `models/bataille_bot_1200.json` à la racine du projet et poussez sur Git.
5. **Production sans GPU :** Le serveur Render charge uniquement `models/bataille_bot_1200.json` en pur Python (< 50 ms/coup, aucune dépendance `torch` requise dans `requirements.txt`).
