import os
import numpy as np
from tensorflow.keras.preprocessing import image, sequence, text
from tensorflow.keras.applications.vgg16 import VGG16, preprocess_input
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout, add
from tensorflow.keras.utils import to_categorical, plot_model

# -----------------------------
# 1. Feature Extraction
# -----------------------------
def extract_features(directory):
    model = VGG16()
    model = Model(inputs=model.inputs, outputs=model.layers[-2].output)
    features = {}
    for img_name in os.listdir(directory):
        img_path = os.path.join(directory, img_name)
        img = image.load_img(img_path, target_size=(224,224))
        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        feature = model.predict(x, verbose=0)
        features[img_name] = feature
    return features

# -----------------------------
# 2. Load Captions
# -----------------------------
def load_captions(file_path):
    captions = {}
    with open(file_path, 'r') as f:
        for line in f:
            tokens = line.strip().split('\t')
            if len(tokens) < 2: continue
            img_id, caption = tokens
            img_id = img_id.split('.')[0] + ".jpg"
            if img_id not in captions:
                captions[img_id] = []
            captions[img_id].append("startseq " + caption + " endseq")
    return captions

# -----------------------------
# 3. Tokenizer
# -----------------------------
def create_tokenizer(captions):
    lines = []
    for key in captions: lines.extend(captions[key])
    tokenizer = text.Tokenizer()
    tokenizer.fit_on_texts(lines)
    return tokenizer

# -----------------------------
# 4. Data Generator
# -----------------------------
def data_generator(captions, features, tokenizer, max_length, vocab_size, batch_size=32):
    X1, X2, y = [], [], []
    while True:
        for key, caps in captions.items():
            feature = features[key][0]
            for cap in caps:
                seq = tokenizer.texts_to_sequences([cap])[0]
                for i in range(1,len(seq)):
                    in_seq, out_seq = seq[:i], seq[i]
                    in_seq = sequence.pad_sequences([in_seq], maxlen=max_length)[0]
                    out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]
                    X1.append(feature)
                    X2.append(in_seq)
                    y.append(out_seq)
                    if len(X1) == batch_size:
                        yield ([np.array(X1), np.array(X2)], np.array(y))
                        X1, X2, y = [], [], []

# -----------------------------
# 5. Define Model
# -----------------------------
def define_model(vocab_size, max_length):
    # Feature extractor model
    inputs1 = Input(shape=(4096,))
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)
    # Sequence model
    inputs2 = Input(shape=(max_length,))
    se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)
    # Decoder
    decoder1 = Dense(256, activation='relu')(fe2)
    merged = add([decoder1, se3])
    outputs = Dense(vocab_size, activation='softmax')(merged)
    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    return model

# -----------------------------
# 6. Generate Caption
# -----------------------------
def generate_caption(model, tokenizer, photo, max_length):
    in_text = 'startseq'
    for _ in range(max_length):
        sequence_seq = tokenizer.texts_to_sequences([in_text])[0]
        sequence_pad = sequence.pad_sequences([sequence_seq], maxlen=max_length)
        yhat = model.predict([photo, sequence_pad], verbose=0)
        yhat = np.argmax(yhat)
        word = tokenizer.index_word.get(yhat, None)
        if word is None: break
        in_text += ' ' + word
        if word == 'endseq': break
    final_caption = in_text.split()[1:-1]
    return ' '.join(final_caption)

# -----------------------------
# 7. Main Execution
# -----------------------------
if __name__ == "__main__":
    images_path = "images/"       # Folder with images
    captions_file = "captions.txt" # Captions file

    print("Extracting features...")
    features = extract_features(images_path)

    print("Loading captions...")
    captions = load_captions(captions_file)

    tokenizer = create_tokenizer(captions)
    vocab_size = len(tokenizer.word_index) + 1
    max_length = max(len(c.split()) for caps in captions.values() for c in caps)

    model = define_model(vocab_size, max_length)

    print("Training model...")
    generator = data_generator(captions, features, tokenizer, max_length, vocab_size, batch_size=32)
    steps = sum(len(c) for c in captions.values())
    model.fit(generator, epochs=20, steps_per_epoch=steps, verbose=1)

    # Test caption generation
    sample_image = list(features.values())[0]
    caption = generate_caption(model, tokenizer, sample_image, max_length)
    print("Generated Caption:", caption)
