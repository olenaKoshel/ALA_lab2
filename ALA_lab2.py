import numpy as np
import matplotlib.pyplot as plt
from matplotlib.image import imread
from sklearn.decomposition import PCA

def compute_eigenvalues_eigenvectors(matrix):
    eigenvalues, eigenvectors = np.linalg.eig(matrix)
    eigenvalues = np.real(eigenvalues)
    eigenvectors = np.real(eigenvectors)
    
    print("eigenvalues:")
    print(eigenvalues)
    print("\neigenvectors (columns):")
    print(eigenvectors)
    
    print("\nverification A·v=λ·v:")
    for i in range(len(eigenvalues)):
        v = eigenvectors[:, i]
        lambda_val = eigenvalues[i]
        Av = np.dot(matrix, v)
        lambda_v = lambda_val * v
        is_equal = np.allclose(Av, lambda_v)
        print(f"eigenvalue {i+1}: λ={lambda_val:.4f}, verification: {is_equal}")
    
    return eigenvalues, eigenvectors


def pca_image_compression(image_path):
    image_raw = imread(image_path)
    print("original image shape:", image_raw.shape)
    
    plt.figure(figsize=(10, 6))
    plt.imshow(image_raw)
    plt.title("original image")
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    
    image_sum = image_raw.sum(axis=2)
    print("\nshape after sum:", image_sum.shape)
    
    image_bw = image_sum / image_sum.max()
    print("black and white image shape:", image_bw.shape)
    
    plt.figure(figsize=(10, 6))
    plt.imshow(image_bw, cmap='gray')
    plt.title("black and white image")
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    
    pca = PCA(n_components=min(image_bw.shape))
    pca.fit(image_bw)
    
    cumulative_variance = np.cumsum(pca.explained_variance_ratio_) * 100
    n_components_95 = np.argmax(cumulative_variance >= 95) + 1
    print(f"\ncomponents needed for 95% variance: {n_components_95}")
    
    plt.figure(figsize=(10, 6))
    plt.plot(cumulative_variance)
    plt.axhline(y=95, color='r', linestyle='--', label='95% variance')
    plt.axvline(x=n_components_95, color='g', linestyle='--', 
                label=f'{n_components_95} components')
    plt.xlabel('principal components')
    plt.ylabel('cumulative explained variance (%)')
    plt.title('cumulative explained variance by components')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    pca_95 = PCA(n_components=n_components_95)
    image_transformed = pca_95.fit_transform(image_bw)
    image_reconstructed_95 = pca_95.inverse_transform(image_transformed)
    
    plt.figure(figsize=(10, 6))
    plt.imshow(image_reconstructed_95, cmap='gray')


    plt.title(f'reconstructed image ({n_components_95} components, 95% variance)')
    plt.axis('off')
    plt.tight_layout()
    plt.show()
    
    component_counts = [5, 15, 25, 75, 100, 170]
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    for idx, n_comp in enumerate(component_counts):
        pca_temp = PCA(n_components=min(n_comp, min(image_bw.shape)))
        img_transformed = pca_temp.fit_transform(image_bw)
        img_reconstructed = pca_temp.inverse_transform(img_transformed)
        
        axes[idx].imshow(img_reconstructed, cmap='gray')
        axes[idx].set_title(f'components: {n_comp}')
        axes[idx].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    print(f"\n- {component_counts[0]} components: poor quality")
    print(f"- {n_components_95} components (95%): good quality, lost sharpness")
    print(f"- {component_counts[-1]} components: high quality, sharp image")


def encrypt_message(message, key_matrix):


    message_vector = np.array([ord(char) for char in message])
    eigenvalues, eigenvectors = np.linalg.eig(key_matrix)
    diagonalized_key_matrix = np.dot(np.dot(eigenvectors, np.diag(eigenvalues)), 
                                      np.linalg.inv(eigenvectors))
    encrypted_vector = np.dot(diagonalized_key_matrix, message_vector)
    return encrypted_vector


def decrypt_message_(encrypted_vector, key_matrix):

    eigenvalues, eigenvectors = np.linalg.eig(key_matrix)
    diagonalized_key_matrix = np.dot(np.dot(eigenvectors, np.diag(eigenvalues)), 
                                      np.linalg.inv(eigenvectors))
    inv_diagonalized = np.linalg.inv(diagonalized_key_matrix)
    decrypted_vector = np.dot(inv_diagonalized, encrypted_vector)
    decrypted_message = ''.join([chr(int(np.real(num).round())) 
                                  for num in decrypted_vector])
    return decrypted_message


test_matrix = np.array([[4, 2], [1, 3]])
print("test matrix:")
print(test_matrix)
print()

eigenvals, eigenvects = compute_eigenvalues_eigenvectors(test_matrix)

print("task 2: pca image compression")

pca_image_compression('/Users/olenakoshel/Downloads/25458b70db7894b8e78daef4b1c70fb1.jpg')

print("\n" + "="*50)
print("task 3: cryptography")

message = "Hello, World!"
key_matrix = np.random.randint(0, 256, (len(message), len(message)))

print(f"original message: {message}")

encrypted = encrypt_message(message, key_matrix)
print(f"\nencrypted message:")
print(encrypted)

decrypted = decrypt_message_(encrypted, key_matrix)
print(f"\ndecrypted message: {decrypted}")