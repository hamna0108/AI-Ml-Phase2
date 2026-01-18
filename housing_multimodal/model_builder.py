from tensorflow.keras import layers, models

def build_multimodal_model(tabular_dim):
    # Branch 1: Tabular (MLP)
    mlp_in = layers.Input(shape=(tabular_dim,))
    x_tab = layers.Dense(16, activation="relu")(mlp_in)
    x_tab = layers.Dense(8, activation="relu")(x_tab)

    # Branch 2: Image (CNN)
    cnn_in = layers.Input(shape=(64, 64, 3))
    x_img = layers.Conv2D(16, (3, 3), activation='relu', padding="same")(cnn_in)
    x_img = layers.MaxPooling2D((2, 2))(x_img)
    x_img = layers.Flatten()(x_img)
    x_img = layers.Dense(16, activation="relu")(x_img)

    # Fusion
    combined = layers.concatenate([x_tab, x_img])
    
    # Final Regression Head
    output = layers.Dense(4, activation="relu")(combined)
    output = layers.Dense(1, activation="linear")(output)

    return models.Model(inputs=[mlp_in, cnn_in], outputs=output)