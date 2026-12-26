# How it works

This page covers how the web app shows answers and how it keeps visitors apart.

## How answers are shown

- **Everything is plain text.** Answers, passages and file names come from a model or from someone's
  file, so none of it is trusted. A web address is shown as text, never as a link to click.
- **Nothing loads on its own.** No image, link or font is fetched because of what a document or an
  answer says. The page's own code may not contain an element that could; a lint rule and rendering
  tests with hostile text check this. A content security policy also tells the browser to load only
  from the app itself.
- **Each cited passage carries its own location,** taken from the stored passage and never from what
  the model wrote.
- **Page numbers count from the start of the file,** not the number printed on the page. "Pages
  24-26 of the file" may be sheets that print another number, after a cover and front matter. Some
  PDF readers show the printed number in their page box instead: page 24 of the sample's file is
  labelled 19.
- **A document's words are set in a serif typeface** and marked with a line, so that they do not look
  like the model's own.
- **Each question is answered on its own.** Earlier questions and answers are not sent to the model,
  so "and the year after?" will not work: write the whole question. This is deliberate. Every score
  in [results.md](results.md) was measured on questions that stand alone, and a chat that carries
  its history forward would be a different pipeline that nobody has measured. Turning a follow-up
  into a whole question is the query rewriting that is on hold.

## How visitors are kept apart

- **A session is a private workspace.** The server makes its id at random and hands the browser a
  signed token. The workspace comes only from that token, never from anything else in a request.
- **The database enforces it too, for documents.** The web app has its own login, which is not a
  superuser. For the documents, their passages and the saved vectors, row-level security shows it
  only the rows of the workspace it is working in, and none if the code forgets to name one. It
  cannot read the evaluation documents at all, and it cannot write to the sample. The tables of
  sessions, uploads (with each file's name) and spending have no such rule: there, only the code's
  own filters keep visitors apart.
- **It was tested through the real API and models.** Two sessions, each with its own file: nothing
  from one appeared in the other, in either direction, and neither could see the other's upload. A
  separate end-to-end run stored one file of each of the six types, got nine cited answers to nine
  questions, and left no rows behind after the delete. Both runs were made before the browser page
  was rebuilt. The rules for sessions, spending and deleting have changed since in two ways: how the
  address behind the new-session limit is taken, and that a file left by a crash is deleted at the
  next start.
- **One limitation remains:** the evaluation code, the ingest command and the command-line question
  still connect to the database as a superuser, which row-level security does not bind outside the
  scoped transactions. The web app does not use that connection. See
  [Security limits](security.md#security-limits).
- **Your text goes to OpenAI:** a file's text to be embedded, and the ten passages found, with the
  question, to be answered. Nothing you upload or ask is written to the app's logs.
