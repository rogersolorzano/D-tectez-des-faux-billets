import joblib
import pandas as pd
import sys
import os

# =========================
# 1. Chargement du modèle
# =========================

MODEL_PATH = "modele_detection_billets_svm.joblib"

if not os.path.exists(MODEL_PATH):
    print(f"❌ Modèle introuvable : {MODEL_PATH}")
    sys.exit()

model = joblib.load(MODEL_PATH)

# =========================
# 2. Fonction de prédiction
# =========================

def predict_from_dataframe(df):
    try:
        # Nettoyage noms colonnes
        df.columns = df.columns.str.strip()

        # Suppression colonne inutile si présente
        if "id" in df.columns:
            df = df.drop(columns=["id"])

        # 🔥 ALIGNEMENT AUTOMATIQUE AVEC LE MODÈLE
        df = df[model.feature_names_in_]

        predictions = model.predict(df)
        return predictions, df

    except Exception as e:
        print("❌ Erreur lors de la prédiction :", e)
        return None, None


# =========================
# 3. Mode CSV
# =========================

def predict_from_csv(file_path):
    if not os.path.exists(file_path):
        print(f"❌ Fichier introuvable : {file_path}")
        return

    try:
        df = pd.read_csv(file_path)

        print("\n📂 Données chargées :")
        print(df.head())

        predictions, df_clean = predict_from_dataframe(df)

        if predictions is not None:
            probas = model.predict_proba(df_clean)[:, 1]

            df["prediction"] = predictions
            df["probabilité_vrai"] = probas

            print("\n✅ Résultats :")
            print(df)

    except Exception as e:
        print("❌ Erreur lecture CSV :", e)


# =========================
# 4. Mode manuel
# =========================

def predict_manual():
    print("\n🧾 Entrez les caractéristiques du billet :")

    try:
        data = {
            "diagonal": [float(input("Diagonal : "))],
            "height_left": [float(input("Height left : "))],
            "height_right": [float(input("Height right : "))],
            "margin_low": [float(input("Margin low : "))],
            "margin_up": [float(input("Margin up : "))],
            "length": [float(input("Length : "))]
        }

        df = pd.DataFrame(data)

        predictions, df_clean = predict_from_dataframe(df)

        if predictions is not None:
            proba = model.predict_proba(df_clean)[0][1]

            result = "💶 VRAI billet" if predictions[0] == 1 else "❌ FAUX billet"

            print("\nRésultat :", result)
            print(f"Probabilité d'être un vrai billet : {proba:.2f}")

    except ValueError:
        print("❌ Veuillez entrer des valeurs numériques valides.")


# =========================
# 5. Menu principal
# =========================

def main():
    print("=== Détection de faux billets ===")

    print("\nChoisissez une option :")
    print("1 - Tester un fichier CSV")
    print("2 - Entrer les valeurs manuellement")

    choice = input("Votre choix (1/2) : ")

    if choice == "1":
        path = input("Chemin du fichier CSV : ")
        predict_from_csv(path)

    elif choice == "2":
        predict_manual()

    else:
        print("❌ Choix invalide")


if __name__ == "__main__":
    main()