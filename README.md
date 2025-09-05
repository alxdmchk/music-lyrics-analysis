Text Mining and Social Media Mining: Analysing music lyrics from 1950 to
2019
================
Alex Demchuk
March 01, 2024

- [Inroduction](#inroduction)
- [Data Exploration](#data-exploration)
- [Word Trends Across Lyrics](#word-trends-across-lyrics)
- [Word Trends Across Decades](#word-trends-across-decades)
- [Topic Modeling with LDA](#topic-modeling-with-lda)
- [Clustering](#clustering)
- [Topic Modeling vs. Clustering](#topic-modeling-vs-clustering)
- [Sentiment Analysis (Bing)](#sentiment-analysis-bing)
- [Sentiments of Jazz (AFINN)](#sentiments-of-jazz-afinn)
- [Sentiment by Decade (Bing)](#sentiment-by-decade-bing)
- [Conclusion](#conclusion)

## Inroduction

Music has always been more than just sound — it is a mirror of human
life. Through its rhythms, genres, and especially its lyrics, music
captures emotions, cultural shifts, and the stories of entire
generations. Lyrics, in particular, carry narratives that reflect how
people think, feel, and experience the world.

In this project, I set out to trace the evolution of song lyrics from
1950 to 2019. The goal is to uncover what stories the music of different
decades tells us: Which words and themes dominate certain eras? How do
emotions expressed in lyrics shift over time? And what can we learn
about society from the songs people wrote and listened to?

To answer these questions, I use several approaches. First, I look at
the most frequent words and phrases to capture the “vocabulary” of each
era. Then, with topic modeling, I reveal hidden themes within the
lyrics, while sentiment analysis helps to understand the emotional
undertone of songs — from joy and love to anger and sadness. I also
apply clustering methods to see how songs naturally group together based
on their lyrical content, and I compare these clusters with the thematic
structure revealed by topic modeling.

Finally, by following these patterns across decades, I aim to tell the
story of how music lyrics evolved — how language, emotions, and cultural
perspectives changed from the 1950s to the 2010s, leaving behind a
lyrical timeline of society itself.

## Data Exploration

The dataset forms the backbone of this story. After preparing and
transforming the features, I added a new dimension: the “Decade.” Each
record now includes the artist name, track title, release year
(1950–2019), genre (7 categories), lyrics, topic (8 categories), decade
(7 categories), and several standardized song characteristics (scaled
from 0 to 1). The lyrics corpus has been carefully cleaned and stemmed,
ensuring that the analysis focuses on meaning rather than noise.

``` r
library(ggplot2)
library(tidytext)
library(dplyr)
library(tidyverse)
library(topicmodels)
library(tm)
library(cluster)
library(textmineR)
library(wordcloud)
library(caret)
library(tidyr)

data <- read.csv2("data/tcc_ceds_music.csv", sep = ",")

# Converting factor variables
data$topic <- as.factor(data$topic)
data$genre <- as.factor(data$genre)
data$artist_name <- as.factor(data$artist_name)
data$X <- as.factor(data$X)
# Breakpoints for each decade
decade_breaks <- c(1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020)
# Labels for each decade
decade_labels <- c("50s", "60s", "70s", "80s", "90s", "00s", "10s")
# Generate the Decade factor column
data$decade <- cut(data$release_date, breaks = decade_breaks, labels = decade_labels,
    right = FALSE)
data$release_date <- as.factor(data$release_date)
# Converting the rest of variables to numeric
data[, c(8:29, 31)] <- lapply(data[, c(8:29, 31)], as.numeric)

corpus <- VCorpus(VectorSource(data$lyrics))
dtm <- DocumentTermMatrix(corpus)
frequent <- findFreqTerms(dtm, 20000)
head(frequent, 15)
```

    ## [1] "come" "know" "like" "time"

``` r
glimpse(data)
```

    ## Rows: 28,372
    ## Columns: 32
    ## $ X                        <fct> 0, 4, 6, 10, 12, 14, 15, 17, 20, 23, 28, 32, …
    ## $ artist_name              <fct> "mukesh", "frankie laine", "johnnie ray", "pé…
    ## $ track_name               <chr> "mohabbat bhi jhoothi", "i believe", "cry", "…
    ## $ release_date             <fct> 1950, 1950, 1950, 1950, 1950, 1950, 1950, 195…
    ## $ genre                    <fct> pop, pop, pop, pop, pop, pop, pop, pop, pop, …
    ## $ lyrics                   <chr> "hold time feel break feel untrue convince sp…
    ## $ len                      <int> 95, 51, 24, 54, 48, 98, 179, 21, 30, 61, 113,…
    ## $ dating                   <dbl> 0.0005980861, 0.0355371338, 0.0027700831, 0.0…
    ## $ violence                 <dbl> 0.0637461276, 0.0967767423, 0.0027700832, 0.0…
    ## $ world.life               <dbl> 0.0005980862, 0.4434351738, 0.0027700833, 0.0…
    ## $ night.time               <dbl> 0.0005980862, 0.0012836971, 0.0027700833, 0.0…
    ## $ shake.the.audience       <dbl> 0.0005980861, 0.0012836971, 0.0027700831, 0.0…
    ## $ family.gospel            <dbl> 0.0488570152, 0.0270074774, 0.0027700831, 0.0…
    ## $ romantic                 <dbl> 0.0171043389, 0.0012836971, 0.1585644657, 0.4…
    ## $ communication            <dbl> 0.2637508813, 0.0012836971, 0.2506679099, 0.0…
    ## $ obscene                  <dbl> 0.0005980862, 0.0012836971, 0.0027700833, 0.0…
    ## $ music                    <dbl> 0.0392883659, 0.1180338412, 0.3237940522, 0.0…
    ## $ movement.places          <dbl> 0.0005980862, 0.0012836971, 0.0027700835, 0.1…
    ## $ light.visual.perceptions <dbl> 0.0005980861, 0.2126810672, 0.0027700833, 0.0…
    ## $ family.spiritual         <dbl> 0.0005980861, 0.0511241990, 0.0027700833, 0.0…
    ## $ like.girls               <dbl> 0.0005980862, 0.0012836971, 0.0027700835, 0.0…
    ## $ sadness                  <dbl> 0.3802988952, 0.0012836971, 0.0027700832, 0.2…
    ## $ feelings                 <dbl> 0.1171754514, 0.0012836972, 0.2254223233, 0.0…
    ## $ danceability             <dbl> 0.3577385, 0.3317448, 0.4562981, 0.6869923, 0…
    ## $ loudness                 <dbl> 0.4541189, 0.6475399, 0.5852883, 0.7444043, 0…
    ## $ acousticness             <dbl> 0.99799197, 0.95481923, 0.84036129, 0.0839348…
    ## $ instrumentalness         <dbl> 9.018219e-01, 1.528340e-06, 0.000000e+00, 1.9…
    ## $ valence                  <dbl> 0.33944765, 0.32502061, 0.35181369, 0.7753503…
    ## $ energy                   <dbl> 0.1371102, 0.2632403, 0.1391123, 0.7437357, 0…
    ## $ topic                    <fct> sadness, world/life, music, romantic, romanti…
    ## $ age                      <dbl> 1.0000000, 1.0000000, 1.0000000, 1.0000000, 1…
    ## $ decade                   <fct> 50s, 50s, 50s, 50s, 50s, 50s, 50s, 50s, 50s, …

## Word Trends Across Lyrics

The plot below offers a comprehensive view of the total word counts
spanning the entire corpus, sorted in descending order.

The most frequent words observed include ‘know’, ‘like’, ‘time’, and
‘come’. A notable cluster of words emerging as the second most prevalent
consists of ‘go’, ‘feel’, ‘yeah’, ‘away’, ‘heart’, and ‘life’, among
others.

``` r
# Tokenizing text
tokens_lyrics <- data %>%
    unnest_tokens(word, lyrics)

# Counting words
word_counts_all <- tokens_lyrics %>%
    count(word) %>%
    filter(n > 10000) %>%
    mutate(word = fct_reorder(word, n))

# Visualizing counts
ggplot(word_counts_all, aes(x = word, y = n)) + geom_col(fill = "darkgreen") + coord_flip() +
    ggtitle("Lyrics word count") + xlab("Word") + ylab("Number of Appearances") +
    theme(plot.title = element_text(face = "bold"))
```

![](plots/world_trends-1.png)<!-- -->

However, what’s most intriguing are the words that representing various
genres.

Below, the subsequent plot provides a detailed breakdown, showcasing
word counts specific to each genre.

``` r
# Prepare word_counts to plot
word_counts_genre <- tokens_lyrics %>%
    count(word, genre) %>%
    filter(n > 1000) %>%
    mutate(word = fct_reorder(word, n))

word_counts <- tokens_lyrics %>%
    count(word, genre) %>%
    group_by(genre) %>%
    top_n(15, n) %>%
    ungroup() %>%
    mutate(word2 = fct_reorder(word, n))

# Plot word counts across genres
ggplot(word_counts, aes(x = word2, y = n, fill = genre)) + geom_col(show.legend = FALSE) +
    facet_wrap(~genre, scales = "free_y") + coord_flip() + ggtitle("Top 15 words by Music Genre") +
    xlab("Words") + ylab("Number of Appearances") + theme(plot.title = element_text(face = "bold"))
```

![](plots/trends_across_genres-1.png)<!-- -->

## Word Trends Across Decades

Every decade leaves behind its own lyrical fingerprint — a set of words
that dominate songs and reveal what mattered most to listeners and
artists at the time. To compare decades fairly, I normalized the data:
instead of looking at raw word counts, I measured how often a word
appeared relative to the total lyrics of that decade. This way, the
analysis highlights true trends in language use, independent of how many
songs were recorded or included in the dataset.

One of the most fascinating discoveries is the journey of the word
“heart.” It was central to the lyrical landscape of the 1950s and 1960s,
symbolizing love, romance, and vulnerability. Then, almost suddenly, it
vanished from prominence in the 1970s. Yet in the 1980s and 1990s,
“heart” returned to the spotlight, reappearing among the top 10 words —
before quietly fading away again in the 2000s and 2010s. This
rise-and-fall pattern suggests not only changing musical trends, but
also shifting ways of expressing emotions in popular culture.

By contrast, “baby” dominated early decades. From the 1950s through the
1970s, it was one of the most common words in lyrics, embodying
intimacy, passion, and youthful energy. But then, just as dramatically,
it disappeared from the top ranks after the 1970s. What once felt
timeless suddenly seemed outdated — a sign that cultural language
evolves as quickly as musical styles themselves.

The most surprising trend comes from the word “want.” It didn’t appear
in the top 10 until the 2010s, where it finally broke through. Its late
arrival may reflect a shift in lyrical focus — from romantic metaphors
like “heart” and affectionate terms like “baby,” toward more direct
expressions of desire, ambition, and self-assertion that resonate with
modern audiences.

The plot below visualizes these changing word frequencies, mapping the
lyrical pulse of each decade and showing how the vocabulary of music
adapts to the spirit of the times.

``` r
# Word counts by decade
word_counts_decade <- tokens_lyrics %>%
    count(word, decade) %>%
    group_by(decade) %>%
    mutate(total_words = sum(n)) %>%
    ungroup() %>%
    mutate(percentage = n/total_words * 100)

# Top words for each decade based on percentage
top_words_decade <- word_counts_decade %>%
    group_by(decade) %>%
    top_n(10, percentage) %>%
    ungroup()

ggplot(top_words_decade, aes(x = reorder(word, percentage), y = percentage, fill = decade)) +
    geom_col(show.legend = FALSE) + facet_wrap(~decade, scales = "free_y") + coord_flip() +
    ggtitle("Top 10 words by Decade") + xlab("Words") + ylab("Percentage of Appearances") +
    theme(plot.title = element_text(face = "bold"))
```

![](plots/trends_across_decades-1.png)<!-- -->

## Topic Modeling with LDA

Individual words show us surface trends, but topics reveal the hidden
structure of lyrics. To uncover these patterns, I applied Latent
Dirichlet Allocation (LDA) after tokenizing the lyrics and creating a
document-term matrix.

The dataset already included 8 predefined topics, and LDA helped test
whether they reflected reality. The outcome was encouraging: the model’s
themes closely aligned with the existing categories, suggesting that
these topics capture genuine lyrical structures.

Next, I compared LDA with clustering results to see how well different
methods agree — and where they uncover different angles of the musical
story.

``` r
# Document-Term Matrix
dtm_lyrics <- tokens_lyrics %>%
    count(word, X) %>%
    cast_dtm(X, word, n) %>%
    as.matrix()

# Let's check if the factor 'topic' in the dataset with 8 levels reflect the
# reality
lda_topics <- LDA(dtm_lyrics, k = 8, method = "Gibbs", control = list(seed = 42)) %>%
    tidy(matrix = "beta")

word_probs <- lda_topics %>%
    group_by(topic) %>%
    top_n(15, beta) %>%
    ungroup() %>%
    mutate(term2 = fct_reorder(term, beta))

word_probs$topic <- factor(word_probs$topic, levels = 1:8, labels = c("violence???",
    "obscene???", "feelings???", "sadness???", "romantic???", "world/life???", "night/time???",
    "music???"))

ggplot(word_probs, aes(term2, beta, fill = as.factor(topic))) + geom_col(show.legend = FALSE) +
    facet_wrap(~topic, scales = "free") + coord_flip() + xlab("Words") + ylab("Distribution over the Corpus") +
    theme(plot.title = element_text(face = "bold"))
```

![](plots/lda-1.png)<!-- -->

## Clustering

While topic modeling uncovers themes through probabilistic methods,
clustering offers another lens: grouping songs by their lyrical
similarity without any predefined structure. To prepare the data, I
worked with both unigram and bigram representations of lyrics and first
addressed a key challenge — repeated words. Left unprocessed, these
could distort the analysis. Using a regular expression with the gsub()
function, I filtered out duplicates, ensuring that clusters reflect
meaning rather than noise.

With the cleaned lyrics, I built a document-term matrix, calculated term
frequencies, and transformed them into an inverse document frequency
(IDF) vector. From there, cosine similarity was computed and converted
into cosine distance, providing a measure of how close or far songs are
in their lyrical space.

A few zero vectors in the TF-IDF matrix caused errors, but after
removing them, I successfully performed clustering into 8 groups. This
structure allowed me to compare the results directly with topic
modeling, highlighting both overlaps and new perspectives in how songs
naturally organize themselves by language.

``` r
# Filter out repeated words in the lyrics
data$lyrics <- gsub("\\b(\\w+)(?: \\1)+\\b", "\\1", data$lyrics, perl = TRUE)

options(viewer.max.cols = Inf)
cols.print = 10
dtm <- CreateDtm(doc_vec = data$lyrics, doc_names = data$decade, ngram_window = c(1,
    2), stopword_vec = c(stopwords::stopwords("en"), stopwords::stopwords(source = "smart")),
    lower = TRUE, remove_punctuation = TRUE, remove_numbers = TRUE, verbose = TRUE,
    cpus = 2)

# Developing the matrix of term counts to get the IDF vector
tf_mat <- TermDocFreq(dtm)

# Converting cosine similarity to cosine distance by subtracting it from 1
tfidf <- t(dtm[, tf_mat$term]) * tf_mat$idf
tfidf <- t(tfidf)

# Handling zero vectors Sum the rows of the TF-IDF matrix
row_sums <- rowSums(tfidf)
zero_vector_indices <- which(row_sums == 0)

# Removing zero vectors from the TF-IDF matrix
tfidf <- tfidf[-zero_vector_indices, ]

csim <- tfidf/sqrt(rowSums(tfidf * tfidf))
rm(tfidf)
csim <- csim %*% t(csim)
cdist <- as.dist(1 - csim)
rm(csim)

hc <- hclust(cdist, "ward.D")
clustering <- cutree(hc, 8)

# Inspecting the clusters
p_words <- colSums(dtm)/sum(dtm)

cluster_words <- lapply(unique(clustering), function(x) {
    rows <- dtm[clustering == x, ]
    rows <- rows[, colSums(rows) > 0]
    colSums(rows)/sum(rows) - p_words[colnames(rows)]
})

# Summary table of the top 5 words defining each cluster
cluster_summary <- data.frame(cluster = unique(clustering), size = as.numeric(table(clustering)),
    top_words = sapply(cluster_words, function(d) {
        paste(names(d)[order(d, decreasing = TRUE)][1:5], collapse = ", ")
    }), stringsAsFactors = FALSE)
cluster_summary
```

    ##   cluster  size                                                top_words
    ## 1       1 23489                          live, life, world, change, head
    ## 2       2  2900                           heart, baby, break, hold, fall
    ## 3       3   957                             home, blue, sing, song, hear
    ## 4       4   702                         bitch, fuck, shit, nigga, niggas
    ## 5       5   171             tonight, time, gonna, night, tonight_tonight
    ## 6       6    14 wonderland, winter, winter_wonderland, walk_winter, walk
    ## 7       7    87                 long, time, long_time, night_long, night
    ## 8       8    49                feel, good, feel_good, good_feel, alright

``` r
# Plotting a word cloud for each cluster
wordcloud::wordcloud(words = names(cluster_words[[1]]), freq = cluster_words[[1]],
    max.words = 30, random.order = FALSE, colors = c("lightgrey", "green", "blue"),
    main = "Cluster 1")
```

``` r
wordcloud::wordcloud(words = names(cluster_words[[2]]), freq = cluster_words[[2]],
    max.words = 30, random.order = FALSE, colors = c("lightgrey", "green", "blue"),
    main = "Cluster 2")
```

``` r
wordcloud::wordcloud(words = names(cluster_words[[3]]), freq = cluster_words[[3]],
    max.words = 30, random.order = FALSE, colors = c("lightgrey", "green", "blue"),
    main = "Cluster 3")
```

``` r
wordcloud::wordcloud(words = names(cluster_words[[4]]), freq = cluster_words[[4]],
    max.words = 30, random.order = FALSE, colors = c("lightgrey", "green", "blue"),
    main = "Cluster 4")
```

``` r
wordcloud::wordcloud(words = names(cluster_words[[5]]), freq = cluster_words[[5]],
    max.words = 30, random.order = FALSE, colors = c("lightgrey", "green", "blue"),
    main = "Cluster 5")
```

``` r
wordcloud::wordcloud(words = names(cluster_words[[6]]), freq = cluster_words[[6]],
    max.words = 30, random.order = FALSE, colors = c("lightgrey", "green", "blue"),
    main = "Cluster 6")
```

``` r
wordcloud::wordcloud(words = names(cluster_words[[7]]), freq = cluster_words[[7]],
    max.words = 30, random.order = FALSE, colors = c("lightgrey", "green", "blue"),
    main = "Cluster 7")
```

``` r
wordcloud::wordcloud(words = names(cluster_words[[8]]), freq = cluster_words[[8]],
    max.words = 30, random.order = FALSE, colors = c("lightgrey", "green", "blue"),
    main = "Cluster 8")
```

![](plots/clusters.png)

## Topic Modeling vs. Clustering

When placed side by side, topic modeling and clustering tell strikingly
similar stories about the data — yet from slightly different angles.
Both approaches reveal meaningful structures in the lyrics, but they do
so in their own ways.

Topic modeling uncovers hidden themes, showing how words distribute
across abstract topics. Clustering, in contrast, groups songs based on
direct similarity, without assuming any predefined structure. Together,
they complement each other: one highlights thematic undercurrents, the
other exposes natural groupings in the lyrical landscape.

Interestingly, the clustering results echoed the topics found by LDA,
though with some variations. A few clusters turned out to be relatively
small, suggesting that reducing the number of groups could improve
clarity and interpretability. Still, the overlap between methods
confirms that the dataset carries consistent patterns — and that music
lyrics, no matter the method of analysis, tend to organize themselves
around recognizable themes.

## Sentiment Analysis (Bing)

Lyrics are not only about stories and themes — they are carriers of
emotion. To trace this emotional dimension, I began with the Bing
sentiment lexicon, which classifies words as positive or negative and
allows us to see the balance of sentiment in songs across decades and
genres.

The analysis revealed a broad emotional spectrum: joy, love, and hope
often dominate, yet traces of sadness, anger, and uncertainty are always
present. While less frequent, these negative tones enrich the lyrical
landscape, reminding us that music has always been a mirror of both
light and shadow in human experience.

These first results provide a foundation for deeper exploration. By
comparing genres and decades, we can uncover how the emotional voice of
music has shifted over time — from the optimism of early rock ’n’ roll
to the raw introspection of modern pop and hip-hop. In doing so,
sentiment analysis adds another layer to the story: the evolving
emotional tapestry woven into the lyrics of popular music.

``` r
tokens_lyrics <- data %>%
    unnest_tokens(word, lyrics)

tokens_lyrics <- tokens_lyrics[, -c(2:4, 6:30)]

sentiment_lyrics <- tokens_lyrics %>%
    inner_join(get_sentiments("loughran"))

sentiment_lyrics %>%
    count(sentiment)
```

    ##      sentiment     n
    ## 1 constraining  1383
    ## 2    litigious  3669
    ## 3     negative 63880
    ## 4     positive 40002
    ## 5  superfluous    63
    ## 6  uncertainty 11906

``` r
genres_sentiment <- tokens_lyrics %>%
    inner_join(get_sentiments("bing")) %>%
    count(genre, index = X, sentiment) %>%
    spread(sentiment, n, fill = 0) %>%
    mutate(sentiment = positive - negative)

genres_sentiment <- genres_sentiment %>%
    group_by(genre) %>%
    mutate(genre_index = row_number()) %>%
    ungroup()

ggplot(genres_sentiment, aes(genre_index, sentiment, fill = genre)) + geom_col(width = 10,
    show.legend = FALSE) + facet_wrap(~genre, ncol = 3, scales = "free_x") + ggtitle("Sentiment analyses by Genres (Bing)") +
    xlab("Song Index") + ylab("Sentiment") + theme(plot.title = element_text(face = "bold"))
```

![](plots/sentiment_by_genre-1.png)<!-- -->

When comparing sentiments by genre, clear emotional contrasts appear.
Pop and reggae stand out with the strongest positivity, filled with
uplifting lyrics about love, joy, and resilience. Country also leans
slightly positive, carrying its familiar themes of storytelling,
relationships, and hope.

At the other end of the spectrum, rock and hip hop skew more negative.
Their lyrical tone reflects struggle, rebellion, and disillusionment —
emotions that match the raw intensity and confrontational energy often
associated with these genres.

A surprising twist comes from two genres that defy expectations. Jazz,
often assumed to be emotionally complex and melancholic, now shows a
stronger positive sentiment, highlighting its smoother, celebratory, and
soulful side. Blues, however — traditionally linked with resilience
despite hardship — leans more negative in sentiment. This suggests that
the genre’s lyrical focus may remain deeply tied to themes of loss,
pain, and longing, shaping its emotional profile in a way that
distinguishes it from others.

Together, these contrasts show how each genre carves out its own
emotional identity, reflecting not only musical style but also the lived
experiences and cultural narratives embedded in the lyrics.

``` r
# Reshaping the data
genres_sentiment_long <- pivot_longer(genres_sentiment, cols = c(negative, positive),
    names_to = "sentiment_type", values_to = "sentiment_quantity")

ggplot(genres_sentiment_long, aes(x = genre, y = sentiment_quantity, fill = sentiment_type)) +
    geom_bar(stat = "identity", position = "dodge") + labs(x = "Genre", y = "Sentiment Quantity",
    fill = "Sentiment") + theme_minimal() + theme(axis.text.x = element_text(angle = 45,
    hjust = 1)) + ggtitle("Comparison of Sentiments by Genre (Bing)") + theme(plot.title = element_text(face = "bold"))
```

![](plots/sentiments_comparison-1.png)<!-- -->

## Sentiments of Jazz (AFINN)

The sentiment analysis of jazz lyrics using the AFINN lexicon produced
an unexpected result: alongside positive terms such as **superb**,
**wonderful**, or **brilliant**, the analysis also surfaced highly
negative and profane words, including **bitch**, **motherfucker**, and
**cunt**. At first glance, this seems entirely at odds with the
traditional image of jazz as elegant, refined, and emotionally nuanced.

Several explanations may account for this outcome. First, the dataset
itself might include songs misclassified as jazz or works from hybrid
genres like jazz-rap, nu-jazz, or acid jazz, where lyrical borrowing
from hip hop and spoken word is common. In such cases, profanity is less
surprising, reflecting the influence of urban and street culture.
Second, the AFINN lexicon evaluates words out of context: terms that may
carry cultural or colloquial meanings within African American
communities are automatically labeled as strongly negative. This can
amplify the weight of rare words in sentiment scores, even if they are
not central to the lyrical themes.

Ultimately, the presence of profanity does not define jazz lyrics as a
whole. Instead, it highlights the permeability of genre boundaries and
the ways in which jazz, particularly in its modern forms, intersects
with other styles. These negative terms should be seen as anomalies or
borrowed voices within the corpus rather than a dominant feature of the
genre.

``` r
afinn <- tryCatch(get_sentiments("afinn"), error = function(e) {
    textdata::lexicon_afinn()
})

# Sentiment analysis on jazz lyrics
jazz_lyrics <- tokens_lyrics %>%
    filter(genre == "jazz")

jazz_sentiments <- jazz_lyrics %>%
    inner_join(afinn, by = "word")

most_positive <- jazz_sentiments %>%
    top_n(10, value) %>%
    arrange(desc(value))

most_negative <- jazz_sentiments %>%
    top_n(10, -value) %>%
    arrange(value)

combined_words <- bind_rows(mutate(most_positive, sentiment = "Positive"), mutate(most_negative,
    sentiment = "Negative"))

ggplot(combined_words, aes(x = reorder(word, value), y = value, fill = sentiment)) +
    geom_col(position = "dodge", width = 0.5) + coord_flip() + labs(x = "Word", y = "Sentiment Score",
    title = "Most Positive and Most Negative Words for Jazz Genre (AFINN)") + scale_fill_manual(values = c(Positive = "green",
    Negative = "red"), name = "Sentiment") + theme(plot.title = element_text(face = "bold"))
```

![](plots/sentiments_jazz-1.png)<!-- -->

## Sentiment by Decade (Bing)

``` r
decade_sentiment <- tokens_lyrics %>%
    inner_join(get_sentiments("bing")) %>%
    count(decade, index = X, sentiment) %>%
    spread(sentiment, n, fill = 0) %>%
    mutate(sentiment = positive - negative)

decade_sentiment_long <- pivot_longer(decade_sentiment, cols = c(negative, positive),
    names_to = "sentiment_type", values_to = "sentiment_quantity")

ggplot(decade_sentiment_long, aes(x = decade, y = sentiment_quantity, fill = sentiment_type)) +
    geom_bar(stat = "identity", position = "dodge") + labs(x = "Decade", y = "Sentiment Quantity",
    fill = "Sentiment") + theme_minimal() + theme(axis.text.x = element_text(angle = 45,
    hjust = 1)) + ggtitle("Comparison of Sentiments by Decade (Bing)") + theme(plot.title = element_text(face = "bold"))
```

![](plots/sentiments_decade-1.png)<!-- -->

Looking at sentiment across decades reveals how closely music mirrors
its time. In the 1950s through the 1970s, still in the shadow of the
Second World War, lyrics carried a rising note of optimism. Songs leaned
toward positivity, often celebrating love, unity, and hope for a
brighter future.

The 1980s, however, brought a shift. Sentiment tilted negative, a turn
that may be linked to economic uncertainty, political tensions, and the
growing popularity of genres like heavy metal, known for darker and more
rebellious themes.

In the 1990s, positivity made a modest comeback — yet this balance
didn’t last. With hip hop gaining prominence in the 2000s and 2010s,
lyrical tone once again skewed negative. Hip hop’s raw storytelling,
often rooted in struggle and social critique, left a clear mark on the
overall sentiment landscape.

Today, the emotional mood of popular music tends to lean more negative
than positive. This ongoing shift underscores how music not only
entertains but also reflects society’s anxieties, conflicts, and
evolving cultural narratives across generations.

## Conclusion

The journey through decades of lyrics shows us how music reflects both
the joys and the struggles of society. From the hopeful tones of the
post-war years to the darker shades of modern times, songs have carried
the emotional pulse of each generation.

By understanding these lyrical patterns, we gain not only historical
insight but also creative inspiration. Let’s use these findings to
encourage the writing of lyrics that uplift, empower, and connect —
fostering a more positive and harmonious musical landscape for the
generations yet to come.

-----------------------------------------------------------------------
Techniques & Tools Used:
R, RStudio, Latent Dirichlet Allocation (LDA), Unsupervised Clustering (Hierarchical with Ward.D Linkage), Data Preparation (Cleaning, Stemming, Standardization, Normalization), Advanced Visualization (Bar Plots, Facet Wraps, Word Clouds), Text Mining (Tokenization, Document-Term Matrix, Term Frequency-Inverse Document Frequency), Sentiment Analysis (Bing, AFINN Lexicons)
