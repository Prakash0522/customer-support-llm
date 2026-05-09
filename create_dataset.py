import pandas as pd
import os

# Sample customer support dataset
data = [
    {"input": "How do I reset my password?", "output": "To reset your password, go to the login page and click 'Forgot Password'. Enter your email and follow the instructions sent to you."},
    {"input": "I can't log into my account.", "output": "Please try resetting your password. If the issue persists, clear your browser cache or try a different browser. Contact support if the problem continues."},
    {"input": "Where is my order?", "output": "You can track your order by logging into your account and visiting the 'My Orders' section. You'll find real-time tracking information there."},
    {"input": "How do I cancel my order?", "output": "To cancel your order, go to 'My Orders', select the order, and click 'Cancel Order'. Cancellations are only possible before the order is shipped."},
    {"input": "I want a refund.", "output": "We offer refunds within 30 days of purchase. Please go to 'My Orders', select the item, and click 'Request Refund'. Our team will process it within 3-5 business days."},
    {"input": "My product arrived damaged.", "output": "We're sorry to hear that! Please take photos of the damaged item and contact our support team. We will arrange a replacement or refund as soon as possible."},
    {"input": "How do I update my email address?", "output": "Go to 'Account Settings' and click on 'Edit Profile'. You can update your email address there. A verification email will be sent to your new address."},
    {"input": "What payment methods do you accept?", "output": "We accept Visa, MasterCard, American Express, PayPal, and Apple Pay. All transactions are secured with SSL encryption."},
    {"input": "Do you offer free shipping?", "output": "Yes! We offer free shipping on all orders over $50. Orders below $50 have a flat shipping rate of $4.99."},
    {"input": "How do I return a product?", "output": "To return a product, visit 'My Orders', select the item, and click 'Return Item'. Print the return label and drop it off at any courier location."},
    {"input": "Can I change my shipping address?", "output": "You can change your shipping address before the order is dispatched. Go to 'My Orders', select the order, and click 'Edit Address'."},
    {"input": "How long does delivery take?", "output": "Standard delivery takes 5-7 business days. Express delivery is available for 2-3 business days at an additional charge."},
    {"input": "My discount code is not working.", "output": "Please make sure the discount code is entered correctly and has not expired. Some codes are only valid for specific products or first-time purchases."},
    {"input": "How do I contact customer support?", "output": "You can reach our customer support team via live chat on our website, email at support@store.com, or call us at 1-800-555-0199 between 9 AM - 6 PM EST."},
    {"input": "Is my personal data safe?", "output": "Yes, we take data privacy very seriously. We use industry-standard encryption and never sell your personal data to third parties. Please review our Privacy Policy for more details."},
    {"input": "How do I subscribe to the newsletter?", "output": "You can subscribe to our newsletter by scrolling to the bottom of any page and entering your email in the 'Subscribe' section."},
    {"input": "I was charged twice for my order.", "output": "We apologize for the inconvenience. Please contact our billing team with your order number and bank statement. We will investigate and issue a refund if a duplicate charge is confirmed."},
    {"input": "How do I delete my account?", "output": "To delete your account, go to 'Account Settings' and scroll to the bottom. Click 'Delete Account' and confirm your decision. Note that this action is irreversible."},
    {"input": "Can I track my return?", "output": "Yes! Once your return is picked up, you'll receive a tracking number via email. You can use this to monitor the return status on the courier's website."},
    {"input": "Do you have a loyalty program?", "output": "Yes, we have a loyalty rewards program! You earn points on every purchase which can be redeemed for discounts. Sign up in 'Account Settings' under 'Rewards'."},
    {"input": "My account is locked.", "output": "Your account may be locked after multiple failed login attempts. Please wait 30 minutes and try again or use the 'Forgot Password' option to reset your credentials."},
    {"input": "How do I apply a promo code?", "output": "At checkout, you'll find a field labeled 'Promo Code'. Enter your code there and click 'Apply'. The discount will be reflected in your total before payment."},
    {"input": "Can I exchange a product?", "output": "Yes, exchanges are allowed within 30 days. Visit 'My Orders', select the item, and choose 'Exchange'. Select the replacement item and we'll process it right away."},
    {"input": "Why was my payment declined?", "output": "Payments can be declined due to incorrect card details, insufficient funds, or bank restrictions. Please check your details or contact your bank. You can also try a different payment method."},
    {"input": "Do you ship internationally?", "output": "Yes, we ship to over 50 countries. International shipping rates and delivery times vary by location. You can check availability at checkout by entering your address."},
]

os.makedirs("data", exist_ok=True)
df = pd.DataFrame(data)
df.to_csv("data/customer_support.csv", index=False)
print(f"✅ Dataset created with {len(df)} samples!")
print(df.head())
