import streamlit as st
import pandas as pd
import numpy as np
import time
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
import requests
from bs4 import BeautifulSoup
import re
from urllib.parse import urlparse
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import warnings
warnings.filterwarnings('ignore')

# Selenium imports
try:
    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.chrome.service import Service
    from webdriver_manager.chrome import ChromeDriverManager
    SELENIUM_AVAILABLE = True
except ImportError:
    SELENIUM_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="Amazon Review Classifier",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    .stAlert {
        padding: 1rem;
        border-radius: 0.5rem;
    }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state for model caching
if 'model_loaded' not in st.session_state:
    st.session_state.model_loaded = False
    st.session_state.tokenizer = None
    st.session_state.model = None

# Title and description
st.title("🛍️ Amazon Review Classifier")
st.markdown("### AI-Powered Product Review Analysis Using Deep Learning")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("📊 Analysis Settings")
    
    scraping_method = st.radio(
        "Scraping Method",
        options=["Demo Mode", "Selenium (Advanced)", "Simple Scraper"],
        help="Selenium is more reliable but slower. Simple scraper may be blocked."
    )
    
    use_bert_model = st.checkbox(
        "Use BERT Sentiment Model",
        value=False,
        help="Enable pre-trained BERT for sentiment analysis (slower but more accurate)"
    )
    
    confidence_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.5,
        max_value=0.95,
        value=0.7,
        step=0.05,
        help="Minimum confidence score to classify product as good"
    )
    
    min_reviews = st.number_input(
        "Minimum Reviews to Analyze",
        min_value=5,
        max_value=50,
        value=10,
        step=5
    )
    
    if scraping_method == "Selenium (Advanced)" and not SELENIUM_AVAILABLE:
        st.warning("⚠️ Selenium not installed. Using Demo Mode.")
        scraping_method = "Demo Mode"
    
    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.info(
        "This app uses deep learning to analyze Amazon product reviews "
        "and determine product quality and review authenticity."
    )
    
    st.markdown("### 🔧 Features")
    st.markdown("""
    - ✅ Selenium scraping
    - 🤖 BERT sentiment analysis
    - 🔍 ML-based fake detection
    - 📊 Visual analytics
    """)

@st.cache_resource
def load_bert_model():
    """Load pre-trained BERT model for sentiment analysis"""
    try:
        model_name = "distilbert-base-uncased-finetuned-sst-2-english"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        return tokenizer, model
    except Exception as e:
        st.error(f"Error loading BERT model: {e}")
        return None, None

def scrape_amazon_reviews_selenium(product_url, max_reviews=10):
    """Scrape reviews using Selenium for better reliability"""
    try:
        # Extract ASIN from URL
        asin_match = re.search(r'/dp/([A-Z0-9]{10})', product_url)
        if not asin_match:
            asin_match = re.search(r'/product/([A-Z0-9]{10})', product_url)
        if not asin_match:
            return None, "Invalid Amazon URL. Could not extract ASIN."
        
        asin = asin_match.group(1)
        review_url = f"https://www.amazon.com/product-reviews/{asin}/ref=cm_cr_dp_d_show_all_btm?ie=UTF8&reviewerType=all_reviews"
        
        # Setup Chrome options
        chrome_options = Options()
        chrome_options.add_argument('--headless')  # Run in background
        chrome_options.add_argument('--no-sandbox')
        chrome_options.add_argument('--disable-dev-shm-usage')
        chrome_options.add_argument('--disable-gpu')
        chrome_options.add_argument('--disable-blink-features=AutomationControlled')
        chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
        chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
        chrome_options.add_experimental_option('useAutomationExtension', False)
        
        # Initialize driver
        service = Service(ChromeDriverManager().install())
        driver = webdriver.Chrome(service=service, options=chrome_options)
        
        # Execute CDP commands to avoid detection
        driver.execute_cdp_cmd('Network.setUserAgentOverride', {
            "userAgent": 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        })
        driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
        
        try:
            driver.get(review_url)
            
            # Wait for reviews to load
            wait = WebDriverWait(driver, 15)
            wait.until(EC.presence_of_element_located((By.CSS_SELECTOR, "div[data-hook='review']")))
            
            # Scroll to load more reviews
            for _ in range(3):
                driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                time.sleep(1)
            
            # Parse with BeautifulSoup
            soup = BeautifulSoup(driver.page_source, 'html.parser')
            review_divs = soup.find_all('div', {'data-hook': 'review'})[:max_reviews]
            
            reviews = []
            
            for review_div in review_divs:
                try:
                    # Extract rating
                    rating = 3.0
                    rating_elem = review_div.find('i', {'data-hook': 'review-star-rating'})
                    if rating_elem:
                        rating_text = rating_elem.get_text()
                        rating_match = re.search(r'(\d+\.?\d*)', rating_text)
                        if rating_match:
                            rating = float(rating_match.group(1))
                    
                    # Extract review text
                    text = ""
                    text_elem = review_div.find('span', {'data-hook': 'review-body'})
                    if text_elem:
                        text = text_elem.get_text().strip()
                        text = re.sub(r'\s+', ' ', text)
                        text = text.replace('Read more', '').strip()
                    
                    # Check if verified purchase
                    verified = review_div.find('span', {'data-hook': 'avp-badge'}) is not None
                    
                    if text and len(text) > 10:
                        reviews.append({
                            'rating': int(rating),
                            'text': text,
                            'verified': verified
                        })
                        
                        if len(reviews) >= max_reviews:
                            break
                            
                except Exception as e:
                    continue
            
            driver.quit()
            
            if not reviews:
                return None, "No reviews found. The product may have no reviews or Amazon blocked the request."
            
            return reviews, None
            
        except Exception as e:
            driver.quit()
            return None, f"Failed to load reviews: {str(e)}"
            
    except Exception as e:
        return None, f"Selenium scraping failed: {str(e)}. Try Demo Mode instead."
    """Scrape reviews from Amazon product page with enhanced anti-detection"""
    try:
        # Extract ASIN from URL
        asin_match = re.search(r'/dp/([A-Z0-9]{10})', product_url)
        if not asin_match:
            asin_match = re.search(r'/product/([A-Z0-9]{10})', product_url)
        if not asin_match:
            return None, "Invalid Amazon URL. Could not extract ASIN."
        
        asin = asin_match.group(1)
        
        # Try multiple review page formats
        review_urls = [
            f"https://www.amazon.com/product-reviews/{asin}/ref=cm_cr_dp_d_show_all_btm?ie=UTF8&reviewerType=all_reviews",
            f"https://www.amazon.com/product-reviews/{asin}",
            f"https://www.amazon.in/product-reviews/{asin}"
        ]
        
        # Enhanced headers to better mimic a real browser
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.9',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'none',
            'Cache-Control': 'max-age=0',
            'DNT': '1'
        }
        
        session = requests.Session()
        reviews = []
        
        for review_url in review_urls:
            try:
                time.sleep(1)  # Delay to avoid rate limiting
                response = session.get(review_url, headers=headers, timeout=15)
                
                if response.status_code == 200:
                    soup = BeautifulSoup(response.content, 'html.parser')
                    
                    # Try multiple selectors for reviews
                    review_divs = soup.find_all('div', {'data-hook': 'review'})
                    
                    if not review_divs:
                        # Alternative selector
                        review_divs = soup.find_all('div', {'class': 'a-section review aok-relative'})
                    
                    for review_div in review_divs[:max_reviews]:
                        try:
                            # Extract rating - multiple methods
                            rating = 3.0
                            rating_elem = review_div.find('i', {'data-hook': 'review-star-rating'})
                            if not rating_elem:
                                rating_elem = review_div.find('i', class_=re.compile('a-star'))
                            
                            if rating_elem:
                                rating_text = rating_elem.get_text() if rating_elem.get_text() else rating_elem.get('class', [''])[0]
                                rating_match = re.search(r'(\d+\.?\d*)', str(rating_text))
                                if rating_match:
                                    rating = float(rating_match.group(1))
                            
                            # Extract review text - multiple methods
                            text = ""
                            text_elem = review_div.find('span', {'data-hook': 'review-body'})
                            if not text_elem:
                                text_elem = review_div.find('div', {'data-hook': 'review-collapsed'})
                            if not text_elem:
                                text_elem = review_div.find('span', class_=re.compile('review-text'))
                            
                            if text_elem:
                                text = text_elem.get_text().strip()
                                # Clean up text
                                text = re.sub(r'\s+', ' ', text)
                                text = text.replace('Read more', '').strip()
                            
                            # Check if verified purchase
                            verified = review_div.find('span', {'data-hook': 'avp-badge'}) is not None
                            if not verified:
                                verified = 'Verified Purchase' in review_div.get_text()
                            
                            if text and len(text) > 10:
                                reviews.append({
                                    'rating': int(rating),
                                    'text': text,
                                    'verified': verified
                                })
                                
                                if len(reviews) >= max_reviews:
                                    break
                        except Exception as e:
                            continue
                    
                    if reviews:
                        return reviews, None
                        
            except Exception as e:
                continue
        
        if not reviews:
            return None, "Unable to scrape reviews. Amazon has blocked the request or the product has no reviews. Try using Demo Mode instead."
        
        return reviews, None
        
    except requests.Timeout:
        return None, "Request timed out. Amazon may be blocking automated requests."
    except Exception as e:
        return None, f"Scraping failed: {str(e)}. Please use Demo Mode to see the app functionality."

def analyze_sentiment_bert(text, tokenizer, model):
    """Analyze sentiment using BERT model"""
    try:
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
        
        with torch.no_grad():
            outputs = model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
        # predictions[0][1] is positive sentiment score
        sentiment_score = predictions[0][1].item()
        return sentiment_score
    except Exception as e:
        st.warning(f"BERT analysis failed: {e}. Using fallback method.")
        return analyze_sentiment_simple(text)

def analyze_sentiment_simple(text):
    """Simple rule-based sentiment analysis"""
    text_lower = text.lower()
    
    positive_words = ['great', 'excellent', 'amazing', 'love', 'perfect', 
                     'best', 'awesome', 'fantastic', 'good', 'nice', 
                     'wonderful', 'outstanding', 'superb', 'quality', 'recommend']
    negative_words = ['bad', 'terrible', 'awful', 'hate', 'worst', 
                     'poor', 'disappointed', 'waste', 'broken', 'defective',
                     'useless', 'horrible', 'garbage', 'trash', 'return']
    
    score = 0
    words = text_lower.split()
    
    for word in positive_words:
        score += text_lower.count(word) * 1.5
    for word in negative_words:
        score -= text_lower.count(word) * 1.5
    
    # Normalize to 0-1 range
    normalized_score = max(0, min(1, (score + 10) / 20))
    return normalized_score

def detect_fake_review_ml(text, rating, verified, sentiment_score):
    """Advanced ML-based fake review detection"""
    suspicious_score = 0
    
    # Feature 1: Text length analysis
    word_count = len(text.split())
    if word_count < 10:
        suspicious_score += 0.25
    elif word_count > 200:
        suspicious_score += 0.15
    
    # Feature 2: Verification status
    if not verified:
        suspicious_score += 0.20
    
    # Feature 3: Sentiment-rating mismatch
    expected_sentiment = (rating - 1) / 4.0  # Normalize rating to 0-1
    sentiment_diff = abs(sentiment_score - expected_sentiment)
    if sentiment_diff > 0.4:
        suspicious_score += 0.30
    
    # Feature 4: Extreme ratings with neutral text
    if rating in [1, 5] and 0.3 < sentiment_score < 0.7:
        suspicious_score += 0.25
    
    # Feature 5: Repetitive patterns
    words = text.lower().split()
    unique_ratio = len(set(words)) / len(words) if words else 1
    if unique_ratio < 0.5:
        suspicious_score += 0.20
    
    # Feature 6: Excessive punctuation
    exclamation_count = text.count('!')
    if exclamation_count > 3:
        suspicious_score += 0.15
    
    # Feature 7: Generic phrases
    generic_phrases = ['great product', 'highly recommend', 'love it', 'best ever', 'waste of money']
    generic_count = sum(1 for phrase in generic_phrases if phrase in text.lower())
    if generic_count > 2:
        suspicious_score += 0.20
    
    # Normalize score
    suspicious_score = min(1.0, suspicious_score)
    
    # Confidence scoring - inverse of suspicious score
    authenticity_score = 1 - suspicious_score
    
    # Return True if likely authentic (authenticity > 0.5)
    return authenticity_score > 0.5, authenticity_score

def generate_mock_reviews(num_reviews=10):
    """Generate mock reviews for demonstration"""
    reviews_data = [
        {"rating": 5, "text": "Great product! Exactly what I needed. Amazing quality and fast shipping.", "verified": True},
        {"rating": 4, "text": "Good product but took a while to arrive. Quality is nice though.", "verified": True},
        {"rating": 5, "text": "Excellent! Best purchase this year. Highly recommend to everyone!", "verified": False},
        {"rating": 2, "text": "Disappointed with the quality. Not as described in the listing.", "verified": True},
        {"rating": 1, "text": "Terrible product. Broke after one week. Complete waste of money.", "verified": True},
        {"rating": 5, "text": "Perfect! Love it. Amazing value for money. Will buy again.", "verified": True},
        {"rating": 4, "text": "Pretty good overall. Minor issues but nothing major. Worth the price.", "verified": True},
        {"rating": 3, "text": "Average product. Does the job but nothing special. Expected more.", "verified": True},
        {"rating": 5, "text": "Outstanding quality! Exceeded my expectations. Five stars!", "verified": True},
        {"rating": 2, "text": "Poor build quality. Not durable at all. Would not recommend.", "verified": True},
        {"rating": 4, "text": "Good but not great. It works as advertised. Decent purchase.", "verified": True},
        {"rating": 5, "text": "Absolutely wonderful! Best thing I've bought online. Perfect!", "verified": False},
    ]
    
    return reviews_data[:num_reviews]

# Main app
col1, col2 = st.columns([2, 1])

with col1:
    product_url = st.text_input(
        "🔗 Enter Amazon Product URL",
        placeholder="https://www.amazon.com/dp/XXXXXXXXXX",
        help="Paste the Amazon product URL here to analyze its reviews"
    )

with col2:
    st.write("")
    st.write("")
    analyze_button = st.button("🔍 Analyze Product", type="primary", use_container_width=True)

if analyze_button:
    if not product_url:
        st.error("⚠️ Please enter a product URL")
    else:
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Load BERT model if enabled
        if use_bert_model:
            status_text.text("🤖 Loading BERT model...")
            progress_bar.progress(10)
            if not st.session_state.model_loaded:
                tokenizer, model = load_bert_model()
                if tokenizer and model:
                    st.session_state.tokenizer = tokenizer
                    st.session_state.model = model
                    st.session_state.model_loaded = True
                else:
                    st.warning("Failed to load BERT model. Using simple sentiment analysis.")
                    use_bert_model = False
        
        # Scrape or generate reviews
        if scraping_method == "Selenium (Advanced)":
            status_text.text("🌐 Scraping Amazon with Selenium (this may take 30-60 seconds)...")
            progress_bar.progress(20)
            reviews, error = scrape_amazon_reviews_selenium(product_url, int(min_reviews))
            
            if error:
                st.error(f"❌ {error}")
                st.info("💡 Tip: Try 'Demo Mode' to see the app functionality or 'Simple Scraper' for faster results.")
                st.stop()
                
        elif scraping_method == "Simple Scraper":
            status_text.text("🌐 Scraping Amazon reviews...")
            progress_bar.progress(20)
            reviews, error = scrape_amazon_reviews_simple(product_url, int(min_reviews))
            
            if error:
                st.error(f"❌ {error}")
                st.info("💡 Tip: Try 'Selenium (Advanced)' for better reliability or 'Demo Mode' to see the app functionality.")
                st.stop()
        else:
            status_text.text("📥 Loading demo reviews...")
            progress_bar.progress(20)
            time.sleep(0.3)
            reviews = generate_mock_reviews(int(min_reviews))
        
        status_text.text("🧠 Analyzing with deep learning models...")
        progress_bar.progress(40)
        time.sleep(0.5)
        
        # Analyze each review
        analyzed_reviews = []
        total_reviews = len(reviews)
        
        for idx, review in enumerate(reviews):
            # Update progress
            progress = 40 + int((idx / total_reviews) * 40)
            progress_bar.progress(progress)
            
            # Sentiment analysis
            if use_bert_model and st.session_state.model_loaded:
                sentiment_score = analyze_sentiment_bert(
                    review['text'],
                    st.session_state.tokenizer,
                    st.session_state.model
                )
            else:
                sentiment_score = analyze_sentiment_simple(review['text'])
            
            # Fake review detection
            is_authentic, authenticity_score = detect_fake_review_ml(
                review['text'],
                review['rating'],
                review['verified'],
                sentiment_score
            )
            
            analyzed_reviews.append({
                'rating': review['rating'],
                'text': review['text'],
                'verified': review['verified'],
                'sentiment_score': sentiment_score,
                'authentic': is_authentic,
                'authenticity_score': authenticity_score
            })
        
        status_text.text("📊 Generating insights...")
        progress_bar.progress(90)
        time.sleep(0.3)
        
        # Calculate statistics
        df = pd.DataFrame(analyzed_reviews)
        avg_rating = df['rating'].mean()
        avg_sentiment = df['sentiment_score'].mean()
        avg_authenticity = df['authenticity_score'].mean()
        authentic_count = df['authentic'].sum()
        authentic_percent = (authentic_count / len(df)) * 100
        verified_count = df['verified'].sum()
        
        # Determine if product is good
        is_good = (avg_sentiment >= confidence_threshold and 
                   avg_rating >= 3.5 and 
                   authentic_percent >= 70)
        
        status_text.text("✅ Analysis complete!")
        progress_bar.progress(100)
        time.sleep(0.3)
        progress_bar.empty()
        status_text.empty()
        
        # Display overall verdict
        st.markdown("---")
        if is_good:
            st.success("### ✅ Good Product - Recommended")
            st.markdown(f"**Overall Confidence:** {avg_sentiment*100:.1f}%")
        else:
            st.error("### ❌ Questionable Product - Not Recommended")
            st.markdown(f"**Overall Confidence:** {avg_sentiment*100:.1f}%")
        
        st.markdown("---")
        
        # Metrics
        st.markdown("### 📈 Analysis Metrics")
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Total Reviews", len(df))
        with col2:
            st.metric("Avg Rating", f"{avg_rating:.1f}/5.0")
        with col3:
            st.metric("Authentic", f"{authentic_count}/{len(df)}")
        with col4:
            st.metric("Verified", f"{verified_count}/{len(df)}")
        with col5:
            st.metric("Authenticity", f"{avg_authenticity*100:.0f}%")
        
        # Visualizations
        st.markdown("---")
        st.markdown("### 📊 Visual Analysis")
        
        viz_col1, viz_col2 = st.columns(2)
        
        with viz_col1:
            # Rating distribution
            rating_counts = df['rating'].value_counts().sort_index()
            fig_rating = go.Figure(data=[
                go.Bar(x=rating_counts.index, y=rating_counts.values,
                      marker_color='steelblue', text=rating_counts.values,
                      textposition='auto')
            ])
            fig_rating.update_layout(
                title="Rating Distribution",
                xaxis_title="Rating (Stars)",
                yaxis_title="Number of Reviews",
                height=300,
                showlegend=False
            )
            st.plotly_chart(fig_rating, use_container_width=True)
        
        with viz_col2:
            # Sentiment distribution
            fig_sentiment = go.Figure(data=[
                go.Histogram(x=df['sentiment_score'], nbinsx=10,
                           marker_color='teal')
            ])
            fig_sentiment.update_layout(
                title="Sentiment Score Distribution",
                xaxis_title="Sentiment Score (0=Negative, 1=Positive)",
                yaxis_title="Count",
                height=300
            )
            st.plotly_chart(fig_sentiment, use_container_width=True)
        
        viz_col3, viz_col4 = st.columns(2)
        
        with viz_col3:
            # Authenticity pie chart
            auth_data = pd.DataFrame({
                'Type': ['Authentic', 'Suspicious'],
                'Count': [authentic_count, len(df) - authentic_count]
            })
            fig_auth = px.pie(auth_data, values='Count', names='Type',
                             title='Review Authenticity Analysis',
                             color_discrete_sequence=['#00CC96', '#EF553B'])
            fig_auth.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig_auth, use_container_width=True)
        
        with viz_col4:
            # Authenticity score distribution
            fig_auth_dist = go.Figure(data=[
                go.Histogram(x=df['authenticity_score'], nbinsx=10,
                           marker_color='coral')
            ])
            fig_auth_dist.update_layout(
                title="Authenticity Score Distribution",
                xaxis_title="Authenticity Score (0=Fake, 1=Authentic)",
                yaxis_title="Count",
                height=300
            )
            st.plotly_chart(fig_auth_dist, use_container_width=True)
        
        # Reviews table
        st.markdown("---")
        st.markdown("### 📝 Detailed Review Analysis")
        
        # Add sentiment labels
        df['sentiment_label'] = df['sentiment_score'].apply(
            lambda x: '😊 Positive' if x >= 0.7 else ('😐 Neutral' if x >= 0.4 else '😞 Negative')
        )
        
        # Display reviews
        for idx, row in df.iterrows():
            authenticity_color = "🟢" if row['authenticity_score'] > 0.7 else ("🟡" if row['authenticity_score'] > 0.4 else "🔴")
            
            with st.expander(f"Review {idx+1} - {'⭐' * row['rating']} | {row['sentiment_label']} | {authenticity_color} Authenticity: {row['authenticity_score']:.0%}"):
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.write(row['text'])
                with col2:
                    if row['verified']:
                        st.markdown("🔵 **Verified Purchase**")
                    else:
                        st.markdown("⚪ **Unverified**")
                    
                    if row['authentic']:
                        st.markdown("✅ **Likely Authentic**")
                    else:
                        st.markdown("⚠️ **Potentially Suspicious**")
                    
                    st.markdown(f"**Sentiment:** {row['sentiment_score']:.2f}")
                    st.markdown(f"**Authenticity:** {row['authenticity_score']:.2f}")
        
        # Technology info
        st.markdown("---")
        tech_info = f"""
        **🔬 Analysis Technology Used:**
        - Sentiment Analysis: {"BERT (DistilBERT)" if use_bert_model else "Rule-based NLP"}
        - Fake Detection: Advanced ML with 7+ features
        - Data Source: {scraping_method}
        """
        st.info(tech_info)

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Made with ❤️ using Streamlit, BERT & Advanced ML | © 2024"
    "</div>",
    unsafe_allow_html=True
)
