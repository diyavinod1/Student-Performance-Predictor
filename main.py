import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class StudentPerformancePredictor:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.results = {}
        self.label_encoders = {}
        self.data_loaded = False
        
    def load_data(self):
        try:
            self.df = pd.read_csv('exams.csv')
            print(f"✅ Dataset loaded successfully with {len(self.df)} students")
            
            print(f"📊 Dataset Shape: {self.df.shape}")
            print(f"📝 Available subjects: Math, Reading, Writing")
            self.data_loaded = True
            
        except FileNotFoundError:
            print("Error: 'exams.csv' file not found!\n")
            print("💡 Please make sure the file is in the same directory as this script\n")
            return False
        except Exception as e:
            print(f"Error loading file: {e}")
            return False
            
        return True
    
    def clean_and_prepare_data(self, target_subject):
        if not self.data_loaded:
            print("Data not loaded properly!\n")
            return False
            
        print(f"\nPreparing to predict {target_subject} scores...")
        
        df_clean = self.df.copy()
        
        missing_values = df_clean.isnull().sum()
        if missing_values.sum() > 0:
            print("Handling missing values...\n")
            numerical_cols = ['math score', 'reading score', 'writing score']
            for col in numerical_cols:
                if col in df_clean.columns and df_clean[col].isnull().sum() > 0:
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
            
            categorical_cols = ['gender', 'race/ethnicity', 'parental level of education', 'lunch', 'test preparation course']
            for col in categorical_cols:
                if col in df_clean.columns and df_clean[col].isnull().sum() > 0:
                    df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
        
        self.target_column = target_subject.lower() + ' score'
        self.target_subject = target_subject
        
        if self.target_column not in df_clean.columns:
            print(f"Error: {self.target_column} not found in dataset!\n")
            return False
            
        self.df_clean = df_clean
        print("Data cleaning completed ! ! !\n")
        return True
    
    def explore_data(self):
        print("\nDataset Overview:")
        print(f"• Total students: {len(self.df_clean)}")
        print(f"• Average Math Score: {self.df_clean['math score'].mean():.1f}")
        print(f"• Average Reading Score: {self.df_clean['reading score'].mean():.1f}")
        print(f"• Average Writing Score: {self.df_clean['writing score'].mean():.1f}")
        
    def preprocess_data(self):
        print(f"\nPreparing data for {self.target_subject} score prediction...")
        
        df_processed = self.df_clean.copy()
        
        feature_columns = [
            'gender', 'parental level of education', 
            'lunch', 'test preparation course'
        ]
        
        other_subjects = ['math score', 'reading score', 'writing score']
        other_subjects.remove(self.target_column)
        feature_columns.extend(other_subjects)
        
        categorical_columns = ['gender', 'parental level of education', 'lunch', 'test preparation course']
        
        for col in categorical_columns:
            if col in df_processed.columns:
                self.label_encoders[col] = LabelEncoder()
                df_processed[col] = self.label_encoders[col].fit_transform(df_processed[col].astype(str))
        
        X = df_processed[feature_columns]
        y = df_processed[self.target_column]
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        self.feature_names = feature_columns
        print("\nData preprocessing completed!")
        print(f"\nTraining on {self.X_train.shape[0]} students")
        print(f"\nTesting on {self.X_test.shape[0]} students")
        
        return True
    
    def train_models(self):
        print(f"\nTraining models to predict {self.target_subject} scores...")
        
        models = {
            'Linear Regression': LinearRegression(),
            'Decision Tree': DecisionTreeRegressor(random_state=42, max_depth=5),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, max_depth=5)
        }
        
        for name, model in models.items():
            if name == 'Linear Regression':
                X_train = self.X_train_scaled
                X_test = self.X_test_scaled
            else:
                X_train = self.X_train
                X_test = self.X_test
            
            model.fit(X_train, self.y_train)
            
            y_pred = model.predict(X_test)
            
            mae = mean_absolute_error(self.y_test, y_pred)
            r2 = r2_score(self.y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
            
            self.models[name] = model
            self.results[name] = {
                'model': model,
                'predictions': y_pred,
                'mae': mae,
                'r2': r2,
                'rmse': rmse
            }
        
        best_model = max(self.results.items(), key=lambda x: x[1]['r2'])[0]
        best_r2 = self.results[best_model]['r2']
        print(f"\nBest model: {best_model} (R² = {best_r2:.3f})")
    
    def evaluate_models(self):
        print(f"\nModel Performance for {self.target_subject} Prediction:")
        print("-" * 50)
        
        comparison_df = pd.DataFrame({
            'Model': list(self.results.keys()),
            'R² Score': [result['r2'] for result in self.results.values()],
            'MAE': [result['mae'] for result in self.results.values()],
            'RMSE': [result['rmse'] for result in self.results.values()]
        }).sort_values('R² Score', ascending=False)
        
        print(comparison_df.to_string(index=False))
        
        return comparison_df.iloc[0]['Model']
    
    def show_feature_importance(self):
        if 'Random Forest' in self.models:
            rf_model = self.models['Random Forest']
            importance = rf_model.feature_importances_
            
            feature_imp_df = pd.DataFrame({
                'Feature': self.feature_names,
                'Importance': importance
            }).sort_values('Importance', ascending=False)
            
            print(f"\nMost Important Factors for {self.target_subject} Scores:")
            print("-" * 50)
            for _, row in feature_imp_df.head(5).iterrows():
                feature_name = row['Feature'].replace('_', ' ').title()
                if 'score' in feature_name.lower():
                    subject = feature_name.split()[0]
                    feature_name = f"{subject} Score"
                print(f"• {feature_name}: {row['Importance']:.3f}")
    
    def get_student_info(self):
        print(f"\nPlease enter student information for {self.target_subject} score prediction:")
        print("-" * 60)
        
        student_info = {}
        
        print("\n\nDemographic Information:")
        gender = self.get_choice_input("Gender", ["male", "female"])
        student_info['gender'] = gender
        
        # ethnicity_options = ["group A", "group B", "group C", "group D", "group E"]
        # ethnicity = self.get_choice_input("Race/Ethnicity", ethnicity_options)
        # student_info['race/ethnicity'] = ethnicity
        
        education_options = [
            "high school", "some high school", "associate's degree", 
            "bachelor's degree", "master's degree", "some college"
        ]
        parent_education = self.get_choice_input("Parent's Education Level", education_options)
        student_info['parental level of education'] = parent_education
        
        print("\n\nSchool Information:")
        lunch = self.get_choice_input("Lunch Type", ["standard", "free/reduced"])
        student_info['lunch'] = lunch
        
        test_prep = self.get_choice_input("Test Preparation Course", ["completed", "none"])
        student_info['test preparation course'] = test_prep
        
        print("\n\nCurrent Test Scores:")
        other_subjects = ['math score', 'reading score', 'writing score']
        other_subjects.remove(self.target_column)
        
        for subject in other_subjects:
            subject_name = subject.replace(' score', '').title()
            while True:
                try:
                    score = int(input(f"Enter {subject_name} Score (0-100): "))
                    if 0 <= score <= 100:
                        student_info[subject] = score
                        break
                    else:
                        print("\nPlease enter a score between 0 and 100")
                except ValueError:
                    print("\nPlease enter a valid number")
        
        return student_info
    
    def get_choice_input(self, prompt, options):
        while True:
            print(f"\n{prompt} options:")
            for i, option in enumerate(options, 1):
                print(f"  {i}. {option.title()}")
            
            try:
                choice = int(input(f"Select {prompt} (1-{len(options)}): "))
                if 1 <= choice <= len(options):
                    return options[choice - 1]
                else:
                    print(f"\nPlease enter a number between 1 and {len(options)}")
            except ValueError:
                print("\nPlease enter a valid number")
    
    def predict_score(self, student_info):
        print(f"\nPredicting {self.target_subject} Score...")
        
        input_df = pd.DataFrame([student_info])
        
        for col, encoder in self.label_encoders.items():
            if col in input_df.columns:
                input_df[col] = encoder.transform([student_info[col]])[0]
        
        input_df = input_df[self.feature_names]
        
        best_model_name = max(self.results.items(), key=lambda x: x[1]['r2'])[0]
        best_model = self.models[best_model_name]
        
        if best_model_name == 'Linear Regression':
            input_processed = self.scaler.transform(input_df)
        else:
            input_processed = input_df
        
        predicted_score = best_model.predict(input_processed)[0]
        
        predicted_score = max(0, min(100, predicted_score))
        
        return predicted_score, best_model_name
    
    def display_prediction_result(self, student_info, predicted_score, best_model_name):
        print("\n" + "="*60)
        print("\nPREDICTION RESULTS")
        print("="*60)
        
        print(f"\n\nStudent Profile:")
        print("-" * 30)
        print(f"• Gender: {student_info['gender'].title()}")
        # print(f"• Race/Ethnicity: {student_info['race/ethnicity'].upper()}")
        print(f"• Parent's Education: {student_info['parental level of education'].title()}")
        print(f"• Lunch: {student_info['lunch'].title()}")
        print(f"• Test Prep: {student_info['test preparation course'].title()}")
        
        other_scores = {k: v for k, v in student_info.items() if 'score' in k}
        for subject, score in other_scores.items():
            subject_name = subject.replace(' score', '').title()
            print(f"• {subject_name} Score: {score}")
        
        print(f"\n\nPrediction Result:")
        print("-" * 30)
        print(f"• Predicted {self.target_subject} Score: {predicted_score:.1f}/100")
        print(f"• Confidence: {self.results[best_model_name]['r2']:.1%} accuracy")
        
        # Performance interpretation
        if predicted_score >= 90:
            performance = "Excellent ! ! !"
            advice = "Keep up the great work!"
        elif predicted_score >= 80:
            performance = "Very Good! "
            advice = "You're doing well!"
        elif predicted_score >= 70:
            performance = "Good! "
            advice = "Solid performance!"
        elif predicted_score >= 60:
            performance = "Satisfactory "
            advice = "Consider additional practice"
        else:
            performance = "Needs Improvement "
            advice = "Focus on study strategies and seek help"
        
        print(f"• Performance Level: {performance}")
        print(f"• Recommendation: {advice}")

def select_subject():
    print("🎓 STUDENT PERFORMANCE PREDICTOR")
    print("=" * 50)
    print("This tool predicts student test scores based on:")
    print("• Demographic information")
    print("• School factors")
    print("• Other test scores")
    print("=" * 50)
    
    subjects = ["Math", "Reading", "Writing"]
    
    print("\nSelect subject to predict:")
    for i, subject in enumerate(subjects, 1):
        print(f"  {i}. {subject} Score")
    
    while True:
        try:
            choice = int(input("\nEnter your choice (1-3): "))
            if 1 <= choice <= 3:
                return subjects[choice - 1]
            else:
                print("\nPlease enter 1, 2, or 3")
        except ValueError:
            print("\nPlease enter a valid number")

def main():
    
    target_subject = select_subject()
    
    predictor = StudentPerformancePredictor()
    
    if not predictor.load_data():
        return
    
    if not predictor.clean_and_prepare_data(target_subject):
        return
    
    predictor.explore_data()
    
    if not predictor.preprocess_data():
        return
    
    predictor.train_models()
    
    best_model = predictor.evaluate_models()
    
    predictor.show_feature_importance()
    
    while True:
        print("\n" + "="*50)
        print(f"READY FOR {target_subject.upper()} SCORE PREDICTION")
        print("="*50)
        
        student_info = predictor.get_student_info()
        
        predicted_score, best_model_name = predictor.predict_score(student_info)
        
        predictor.display_prediction_result(student_info, predicted_score, best_model_name)
        
        another = input("\n\nPredict another student? (yes/no): ").strip().lower()
        if another not in ['yes', 'y', 'yeah']:
            break
    
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"Predicted {target_subject} scores with {predictor.results[best_model]['r2']:.1%} accuracy")
    print("Used demographic and academic factors for prediction")
    print("Provided personalized performance insights")
    print("\nThank you for using the Student Performance Predictor! 🎓")

if __name__ == "__main__":
    main()